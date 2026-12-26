"""CPU tests for the opt-in Triton static prepared-template fast path.

The real plan baking in ``_triton_prepare_invocation`` runs against a fake
Triton kernel object; no GPU or Triton package is required.
"""

import gc
import importlib.util
import inspect
import math
import sys
import types
import weakref

import pytest


def _ensure_triton_imports_for_cpu_tests():
    """Allow the pure runtime layer to be imported on a CPU-only machine."""

    if "triton" in sys.modules:
        return

    try:
        spec = importlib.util.find_spec("triton")
    except (ImportError, ValueError):
        spec = None

    if spec is not None:
        return

    def module(name):
        stub = types.ModuleType(name)
        stub.__path__ = []
        sys.modules[name] = stub

        return stub

    triton = module("triton")
    language = module("triton.language")
    triton.language = language
    extra = module("triton.language.extra")
    language.extra = extra
    libdevice = module("triton.language.extra.libdevice")
    extra.libdevice = libdevice


_ensure_triton_imports_for_cpu_tests()

import torch  # noqa: E402

import ninetoothed.backends.materializers.triton as triton_materializer  # noqa: E402
import ninetoothed.compiler.runtime as runtime  # noqa: E402
from ninetoothed.ir import LaunchABI, LaunchBinding  # noqa: E402


def _x_out_abi():
    return LaunchABI(
        public_args=("x", "out"),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x", access="read"),
            LaunchBinding(name="out", kind="tensor", source="out", access="write"),
        ),
        outputs=("out",),
    )


def _scalar_abi():
    return LaunchABI(
        public_args=("x", "alpha", "out"),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x", access="read"),
            LaunchBinding(name="alpha", kind="scalar", source="alpha"),
            LaunchBinding(name="out", kind="tensor", source="out", access="write"),
        ),
        outputs=("out",),
    )


class _RecordingPlan:
    requires_values = False

    def __init__(self, return_value=None):
        self.calls = []
        self.return_value = return_value

    def __call__(self, values, args, kwargs):
        assert values == ()
        self.calls.append((args, kwargs))

        return self.return_value


class _FreshResultPlan:
    requires_values = False

    def __init__(self):
        self.calls = []
        self.results = []

    def __call__(self, values, args, kwargs):
        assert values == ()
        self.calls.append((args, kwargs))
        result = object()
        self.results.append(result)

        return result


class _ValuePlan:
    requires_values = True

    def __init__(self):
        self.calls = []

    def __call__(self, values, args, kwargs):
        self.calls.append((values, args, kwargs))

        return None


def _make_launch(
    abi,
    *,
    static_template=True,
    low_level=True,
    validate_bindings=None,
    device_types=("cpu",),
    plan_factory=None,
    function=None,
):
    plans = []
    prepares = []
    raw_calls = []

    if function is None:

        def function(*values):
            raw_calls.append(values)

    def prepare_invocation(values, static_values, call_sources):
        plan = plan_factory() if plan_factory is not None else _RecordingPlan()
        plans.append(plan)
        prepares.append((values, static_values, call_sources))

        return plan

    wrapped = runtime._runtime_wrapper(
        function,
        abi,
        low_level=low_level,
        device_types=device_types,
        prepare_invocation=prepare_invocation,
        validate_bindings=validate_bindings,
        static_template=static_template,
    )
    launch = runtime._verified_runtime_launch(wrapped)

    return types.SimpleNamespace(
        wrapped=wrapped,
        launch=launch,
        plans=plans,
        prepares=prepares,
        raw_calls=raw_calls,
    )


def _templates_of(launch):
    try_static = getattr(launch, "_ninetoothed_try_static", None)

    if try_static is None:
        return ()

    return inspect.getclosurevars(try_static).nonlocals["static_templates"]


def _spy_public(monkeypatch):
    calls = []
    original = runtime._public_values

    def public(*args, **kwargs):
        calls.append(1)

        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "_public_values", public)

    return calls


def _contiguous_pair(size=8, dtype=torch.float32):
    return torch.arange(size, dtype=dtype), torch.empty(size, dtype=dtype)


def _strided_pair():
    return torch.arange(16, dtype=torch.float32)[::2], torch.empty(8)


def _offset_pair():
    return torch.arange(16, dtype=torch.float32)[1:9], torch.empty(8)


def _changed_shape_pair():
    return _contiguous_pair(12)


def _changed_dtype_pair():
    return _contiguous_pair(8, torch.float64)


def test_static_template_is_opt_in_and_default_path_is_unchanged(monkeypatch):
    harness = _make_launch(_x_out_abi(), static_template=False)
    public_calls = _spy_public(monkeypatch)

    assert harness.wrapped._ninetoothed_try_static is None
    assert harness.launch._ninetoothed_try_static is None

    for _ in range(2):
        x, out = _contiguous_pair()

        assert harness.launch(x, out) is out

    assert len(public_calls) == 2
    assert len(harness.plans) == 2
    assert len(harness.prepares) == 2
    assert [len(plan.calls) for plan in harness.plans] == [1, 1]
    assert harness.raw_calls == []
    assert _templates_of(harness.wrapped) == ()


def test_static_template_hit_reuses_prepared_invoker_and_returns_live_output(
    monkeypatch,
):
    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)
    first_x, first_out = _contiguous_pair()

    assert harness.launch(first_x, first_out) is first_out
    assert len(public_calls) == 1
    assert len(harness.plans) == 1
    assert len(harness.prepares) == 1
    assert len(_templates_of(harness.wrapped)) == 1

    second_x, second_out = _contiguous_pair()

    assert harness.launch(second_x, second_out) is second_out
    assert len(public_calls) == 1
    assert len(harness.plans) == 1
    assert len(harness.prepares) == 1
    assert harness.raw_calls == []

    plan = harness.plans[0]

    assert len(plan.calls) == 2
    assert plan.calls[0][0][0] is first_x
    assert plan.calls[0][0][1] is first_out
    assert plan.calls[1][0][0] is second_x
    assert plan.calls[1][0][1] is second_out
    assert plan.calls[1][1] == {}
    assert _templates_of(harness.wrapped)[0].prepared.invocation_plan is plan


def test_static_template_hit_skips_binding_guards_weakrefs_and_arming(
    monkeypatch,
):
    harness = _make_launch(_x_out_abi())
    counters = {
        "public": 0,
        "bound": 0,
        "from_values": 0,
        "owner_refs": 0,
        "from_call": 0,
        "arm": 0,
        "weakref": 0,
    }
    original_public = runtime._public_values
    original_bound = runtime._bound_values
    original_from_values = runtime._RuntimeBindingPlan.from_values
    original_owner_refs = runtime._runtime_owner_refs
    original_from_call = runtime._VerifiedRuntimeCall.from_call
    original_arm = runtime._arm_prepared_runtime_launch
    original_weakref = weakref.ref

    def counted_public(*args, **kwargs):
        counters["public"] += 1

        return original_public(*args, **kwargs)

    def counted_bound(*args, **kwargs):
        counters["bound"] += 1

        return original_bound(*args, **kwargs)

    def counted_from_values(cls, *args, **kwargs):
        counters["from_values"] += 1

        return original_from_values(*args, **kwargs)

    def counted_owner_refs(*args, **kwargs):
        counters["owner_refs"] += 1

        return original_owner_refs(*args, **kwargs)

    def counted_from_call(cls, *args, **kwargs):
        counters["from_call"] += 1

        return original_from_call(*args, **kwargs)

    def counted_arm(*args, **kwargs):
        counters["arm"] += 1

        return original_arm(*args, **kwargs)

    def counted_ref(*args, **kwargs):
        counters["weakref"] += 1

        return original_weakref(*args, **kwargs)

    monkeypatch.setattr(runtime, "_public_values", counted_public)
    monkeypatch.setattr(runtime, "_bound_values", counted_bound)
    monkeypatch.setattr(
        runtime._RuntimeBindingPlan,
        "from_values",
        classmethod(counted_from_values),
    )
    monkeypatch.setattr(runtime, "_runtime_owner_refs", counted_owner_refs)
    monkeypatch.setattr(
        runtime._VerifiedRuntimeCall,
        "from_call",
        classmethod(counted_from_call),
    )
    monkeypatch.setattr(runtime, "_arm_prepared_runtime_launch", counted_arm)
    monkeypatch.setattr(
        runtime,
        "weakref",
        types.SimpleNamespace(ref=counted_ref),
    )
    first_x, first_out = _contiguous_pair()

    assert harness.launch(first_x, first_out) is first_out
    assert all(counters.values())

    for key in counters:
        counters[key] = 0

    second_x, second_out = _contiguous_pair()

    assert harness.launch(second_x, second_out) is second_out
    assert counters == dict.fromkeys(counters, 0)
    assert len(_templates_of(harness.wrapped)) == 1
    assert len(harness.plans) == 1
    assert len(harness.plans[0].calls) == 2


def test_static_template_without_outputs_returns_invocation_result(monkeypatch):
    abi = LaunchABI(
        public_args=("x",),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x", access="read"),
        ),
    )
    harness = _make_launch(abi, plan_factory=_FreshResultPlan)
    public_calls = _spy_public(monkeypatch)
    plan = None
    results = []

    for index in range(2):
        result = harness.launch(torch.arange(8.0) + index)
        results.append(result)

    assert len(harness.plans) == 1
    plan = harness.plans[0]
    assert results == plan.results
    assert results[0] is not results[1]
    assert len(plan.calls) == 2
    assert len(public_calls) == 1
    assert len(_templates_of(harness.wrapped)) == 1


@pytest.mark.parametrize(
    ("make_same", "make_changed"),
    (
        pytest.param(_contiguous_pair, _changed_shape_pair, id="shape"),
        pytest.param(_contiguous_pair, _changed_dtype_pair, id="dtype"),
        pytest.param(_contiguous_pair, _strided_pair, id="stride"),
        pytest.param(_contiguous_pair, _offset_pair, id="storage-offset"),
    ),
)
def test_static_template_guard_covers_shape_dtype_stride_and_offset(
    monkeypatch,
    make_same,
    make_changed,
):
    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)
    first_x, first_out = make_same()

    assert harness.launch(first_x, first_out) is first_out
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        1,
        1,
        1,
    )
    second_x, second_out = make_same()

    assert harness.launch(second_x, second_out) is second_out
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    assert len(harness.plans[0].calls) == 2
    changed_x, changed_out = make_changed()

    assert harness.launch(changed_x, changed_out) is changed_out
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        2,
        2,
        2,
    )

    repeat_x, repeat_out = make_changed()

    assert harness.launch(repeat_x, repeat_out) is repeat_out
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[1].calls) == 2
    assert harness.plans[1].calls[1][0][0] is repeat_x
    assert harness.plans[1].calls[1][0][1] is repeat_out
    original_x, original_out = make_same()

    assert harness.launch(original_x, original_out) is original_out
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[0].calls) == 3


def test_static_template_guard_covers_broadcast_zero_stride(monkeypatch):
    def broadcast_pair():
        return torch.arange(8.0).unsqueeze(0).expand(4, 8), torch.empty(4, 8)

    def contiguous_pair():
        return torch.arange(32.0).view(4, 8), torch.empty(4, 8)

    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)
    first_x, first_out = broadcast_pair()

    assert harness.launch(first_x, first_out) is first_out
    assert first_x.stride() == (0, 1)
    second_x, second_out = broadcast_pair()

    assert harness.launch(second_x, second_out) is second_out
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    contiguous_x, contiguous_out = contiguous_pair()

    assert harness.launch(contiguous_x, contiguous_out) is contiguous_out
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    repeat_x, repeat_out = broadcast_pair()

    assert harness.launch(repeat_x, repeat_out) is repeat_out
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[0].calls) == 3
    repeat_contiguous_x, repeat_contiguous_out = contiguous_pair()

    assert harness.launch(repeat_contiguous_x, repeat_contiguous_out) is (
        repeat_contiguous_out
    )
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[1].calls) == 2
    assert harness.plans[0].calls[1][0][0].stride() == (0, 1)
    assert harness.plans[1].calls[1][0][0].stride() == (8, 1)


def test_static_template_guard_covers_device(monkeypatch):
    harness = _make_launch(_x_out_abi(), device_types=("cpu", "meta"))
    public_calls = _spy_public(monkeypatch)

    def cpu_pair():
        return torch.arange(4.0), torch.empty(4)

    def meta_pair():
        return torch.empty(4, device="meta"), torch.empty(4, device="meta")

    first_x, first_out = cpu_pair()

    assert harness.launch(first_x, first_out) is first_out
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        1,
        1,
        1,
    )

    for _ in range(2):
        meta_x, meta_out = meta_pair()

        assert harness.launch(meta_x, meta_out) is meta_out

    # The CPU template must reject a meta tensor with otherwise identical
    # metadata; meta tensors also overlap at address zero, so they never
    # install a template of their own.
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        3,
        3,
        1,
    )
    repeat_x, repeat_out = cpu_pair()

    assert harness.launch(repeat_x, repeat_out) is repeat_out
    assert (len(public_calls), len(harness.plans)) == (3, 3)
    assert len(harness.plans[0].calls) == 2


def test_static_template_guards_typed_scalar_literals(monkeypatch):
    harness = _make_launch(_scalar_abi())
    public_calls = _spy_public(monkeypatch)

    def call(alpha):
        x, out = _contiguous_pair()

        assert harness.launch(x, alpha, out) is out

    call(1)
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        1,
        1,
        1,
    )
    assert harness.prepares[0][1][1] == 1
    assert type(harness.prepares[0][1][1]) is int
    call(1)
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    assert len(harness.plans[0].calls) == 2
    call(2)
    call(2.0)
    call(True)
    assert len(harness.plans) == 4
    assert len(_templates_of(harness.wrapped)) == 4
    assert type(harness.prepares[2][1][1]) is float
    assert harness.prepares[2][1][1] == 2.0
    assert harness.prepares[3][1][1] is True
    call(True)
    call(2.0)
    call(2)
    call(1)
    assert len(public_calls) == 4
    assert len(harness.plans) == 4
    assert [len(plan.calls) for plan in harness.plans] == [3, 2, 2, 2]
    call(3)
    assert len(harness.plans) == 5
    assert len(_templates_of(harness.wrapped)) == 4
    call(1)
    # The integer-1 template was refreshed by its earlier hits and survived
    # the insertion of the integer-3 template.
    assert len(harness.plans) == 5
    assert len(_templates_of(harness.wrapped)) == 4
    assert len(harness.plans[0].calls) == 4
    call(True)
    # The bool template was the least recently used entry and was evicted.
    assert len(harness.plans) == 6
    assert len(_templates_of(harness.wrapped)) == 4


def test_static_template_guards_signed_zero_and_falls_back_for_nan(monkeypatch):
    harness = _make_launch(_scalar_abi())
    public_calls = _spy_public(monkeypatch)

    def call(alpha):
        x, out = _contiguous_pair()

        assert harness.launch(x, alpha, out) is out

    call(0.0)
    call(0.0)
    assert len(public_calls) == 1
    call(-0.0)
    assert len(public_calls) == 2
    assert len(harness.plans) == 2
    assert len(_templates_of(harness.wrapped)) == 2
    assert harness.prepares[0][1][1] == 0.0
    assert harness.prepares[1][1][1] == 0.0
    assert math.copysign(1.0, harness.prepares[0][1][1]) == 1.0
    assert math.copysign(1.0, harness.prepares[1][1][1]) == -1.0
    templates = _templates_of(harness.wrapped)
    assert templates[0].literals[0][2] != templates[1].literals[0][2]
    call(-0.0)
    call(0.0)
    assert len(public_calls) == 2
    assert len(harness.plans) == 2
    assert [len(plan.calls) for plan in harness.plans] == [3, 2]

    nan_harness = _make_launch(_scalar_abi())
    nan_public_calls = _spy_public(monkeypatch)

    for _ in range(3):
        x, out = _contiguous_pair()

        assert nan_harness.launch(x, float("nan"), out) is out

    assert len(nan_public_calls) == 3
    assert len(nan_harness.plans) == 3
    assert all(math.isnan(item[1][1]) for item in nan_harness.prepares)
    assert _templates_of(nan_harness.wrapped) == ()


def test_static_template_falls_back_for_tuple_and_zero_dimensional_scalars(
    monkeypatch,
):
    harness = _make_launch(_scalar_abi())
    public_calls = _spy_public(monkeypatch)

    def call(alpha):
        x, out = _contiguous_pair()

        assert harness.launch(x, alpha, out) is out

    call(2)
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        1,
        1,
        1,
    )
    call((1, 2))
    call(torch.tensor(2))
    call(torch.tensor(2))
    assert (len(public_calls), len(harness.plans), len(_templates_of(harness.wrapped))) == (
        4,
        4,
        1,
    )
    assert harness.prepares[1][1][1] == (1, 2)
    assert all(harness.prepares[index][1][1] == 2 for index in (2, 3))
    assert all(type(harness.prepares[index][1][1]) is int for index in (2, 3))
    call(2)
    assert (len(public_calls), len(harness.plans)) == (4, 4)
    assert len(harness.plans[0].calls) == 2


def test_static_template_skips_non_static_plans_validators_and_non_low_level(
    monkeypatch,
):
    validator_calls = []

    def validator(public):
        validator_calls.append(public)

    validated = _make_launch(_x_out_abi(), validate_bindings=validator)
    public_calls = _spy_public(monkeypatch)

    for _ in range(2):
        x, out = _contiguous_pair()

        assert validated.launch(x, out) is out

    assert len(validator_calls) == 2
    assert len(public_calls) == 2
    assert len(validated.plans) == 2
    assert _templates_of(validated.wrapped) == ()

    valued = _make_launch(_x_out_abi(), plan_factory=_ValuePlan)
    public_calls.clear()

    for _ in range(2):
        x, out = _contiguous_pair()

        assert valued.launch(x, out) is out

    assert len(public_calls) == 2
    assert len(valued.plans) == 2
    assert all(len(plan.calls) == 1 for plan in valued.plans)
    assert all(len(plan.calls[0][0]) == 2 for plan in valued.plans)
    assert _templates_of(valued.wrapped) == ()

    non_low_level = _make_launch(_x_out_abi(), low_level=False)
    public_calls.clear()

    for _ in range(2):
        x, out = _contiguous_pair()

        assert non_low_level.launch(x, out) is out

    assert len(public_calls) == 2
    assert len(non_low_level.plans) == 2
    assert _templates_of(non_low_level.wrapped) == ()


def test_static_template_without_invocation_plan_stays_on_original_path(monkeypatch):
    raw_calls = []

    def function(*values):
        raw_calls.append(values)

    wrapped = runtime._runtime_wrapper(
        function,
        _x_out_abi(),
        device_types=("cpu",),
        static_template=True,
    )
    launch = runtime._verified_runtime_launch(wrapped)
    public_calls = _spy_public(monkeypatch)

    for _ in range(2):
        x, out = _contiguous_pair()

        assert launch(x, out) is out

    assert len(public_calls) == 2
    assert len(raw_calls) == 2
    assert _templates_of(wrapped) == ()


def test_build_static_template_whitelist_rejects_unsupported_shapes():
    abi = _x_out_abi()
    plan = _RecordingPlan()

    def prepared(empty=False, invocation_plan=plan):
        return types.SimpleNamespace(empty=empty, invocation_plan=invocation_plan)

    x, out = _contiguous_pair()

    def build(abi, args, prepared_state=None, kwargs=None, **overrides):
        options = {"low_level": True, "validate_bindings": None}
        options.update(overrides)

        return runtime._build_static_invocation_template(
            prepared_state if prepared_state is not None else prepared(),
            abi,
            args,
            {} if kwargs is None else kwargs,
            **options,
        )

    template = build(abi, (x, out))

    assert template is not None
    assert template.nargs == 2
    assert template.tensor_indices == (0, 1)
    assert template.alias_groups == (0, 1)
    assert template.empty_indices == (1,)
    assert template.literals == ()
    assert [item[0] for item in template.tensors] == [0, 1]
    assert template.tensors[0][1:5] == ((8,), (1,), torch.float32, torch.device("cpu"))

    assert build(abi, (x, out), low_level=False) is None
    assert build(abi, (x, out), validate_bindings=lambda public: None) is None
    assert build(abi, (x,), kwargs={"out": out}) is None
    assert build(abi, (x,)) is None
    assert build(abi, (x, out, out)) is None
    assert build(abi, (x, out), prepared_state=prepared(empty=True)) is None
    assert build(abi, (x, out), prepared_state=prepared(invocation_plan=None)) is None
    assert build(abi, (x, out), prepared_state=prepared(invocation_plan=_ValuePlan())) is None

    named = LaunchABI(
        public_args=abi.public_args,
        kernel_args=abi.kernel_args,
        outputs=abi.outputs,
        named_layout={"parameters": {}},
    )
    constrained = LaunchABI(
        public_args=abi.public_args,
        kernel_args=abi.kernel_args,
        outputs=abi.outputs,
        symbol_constraints=({"symbol": "n"},),
    )
    assert build(named, (x, out)) is None
    assert build(constrained, (x, out)) is None

    class _SubTensor(torch.Tensor):
        pass

    subclass = torch.Tensor._make_subclass(_SubTensor, torch.arange(8.0), False)
    assert build(abi, (subclass, out)) is None

    for binding in (
        LaunchBinding(name="x", kind="jagged_values", source="x"),
        LaunchBinding(name="x", kind="jagged_offsets", source="x"),
        LaunchBinding(name="x", kind="pointer", source="x"),
        LaunchBinding(name="x", kind="unknown", source="x", value=1),
    ):
        unsupported = LaunchABI(
            public_args=("x", "out"),
            kernel_args=(binding, abi.kernel_args[1]),
            outputs=("out",),
        )
        assert build(unsupported, (x, out)) is None

    scalar_abi = _scalar_abi()
    assert build(scalar_abi, (x, torch.tensor(2), out)) is None
    assert build(scalar_abi, (x, (1, 2), out)) is None
    assert build(scalar_abi, (x, float("nan"), out)) is None
    assert build(scalar_abi, (x, 2, out)) is not None
    uncovered = LaunchABI(
        public_args=("x", "extra", "out"),
        kernel_args=abi.kernel_args,
        outputs=("out",),
    )
    assert build(uncovered, (x, None, out)) is None
    shape_only = LaunchABI(
        public_args=("shape_source", "out"),
        kernel_args=(
            LaunchBinding(name="n", kind="shape", source="shape_source", dim=0),
            LaunchBinding(name="out", kind="tensor", source="out", access="write"),
        ),
        outputs=("out",),
    )
    assert build(shape_only, (x, out)) is None
    mixed = LaunchABI(
        public_args=("x", "out"),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x", access="read"),
            LaunchBinding(name="alpha", kind="scalar", source="x"),
            abi.kernel_args[1],
        ),
        outputs=("out",),
    )
    assert build(mixed, (x, out)) is None


def test_static_template_alias_pattern_and_overlap_guards(monkeypatch):
    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)
    first_x, first_out = _contiguous_pair()

    assert harness.launch(first_x, first_out) is first_out
    templates = _templates_of(harness.wrapped)
    assert len(templates) == 1
    assert templates[0].alias_groups == (0, 1)
    aliased = torch.arange(8.0)

    assert harness.launch(aliased, aliased) is aliased
    assert len(public_calls) == 2
    assert len(harness.plans) == 2
    assert len(_templates_of(harness.wrapped)) == 1
    assert harness.plans[1].calls[0][0][0] is aliased
    assert harness.plans[1].calls[0][0][1] is aliased
    repeat_x, repeat_out = _contiguous_pair()

    assert harness.launch(repeat_x, repeat_out) is repeat_out
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[0].calls) == 2

    overlapping = _make_launch(_x_out_abi())

    for _ in range(2):
        base = torch.arange(8.0)
        input_view = base[:8]
        output_view = base[:8]

        assert input_view is not output_view
        assert overlapping.launch(input_view, output_view) is output_view
        del base, input_view, output_view

    assert len(public_calls) == 4
    assert len(overlapping.plans) == 2
    assert _templates_of(overlapping.wrapped) == ()

    inplace_abi = LaunchABI(
        public_args=("x",),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x", access="read_write"),
        ),
        outputs=("x",),
    )
    inplace = _make_launch(inplace_abi)

    for _ in range(2):
        value = torch.arange(8.0)

        assert inplace.launch(value) is value

    assert len(public_calls) == 6
    assert len(inplace.plans) == 2
    assert _templates_of(inplace.wrapped) == ()


def test_static_template_alias_groups_allow_repeated_read_only_input(monkeypatch):
    abi = LaunchABI(
        public_args=("x1", "x2", "out"),
        kernel_args=(
            LaunchBinding(name="x1", kind="tensor", source="x1", access="read"),
            LaunchBinding(name="x2", kind="tensor", source="x2", access="read"),
            LaunchBinding(name="out", kind="tensor", source="out", access="write"),
        ),
        outputs=("out",),
    )
    harness = _make_launch(abi)
    public_calls = _spy_public(monkeypatch)
    shared = torch.arange(8.0)
    out = torch.empty(8)

    assert harness.launch(shared, shared, out) is out
    templates = _templates_of(harness.wrapped)
    assert len(templates) == 1
    assert templates[0].alias_groups == (0, 0, 1)
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    shared_again = torch.arange(8.0) + 1
    out_again = torch.empty(8)

    assert harness.launch(shared_again, shared_again, out_again) is out_again
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    assert harness.plans[0].calls[1][0][0] is shared_again
    assert harness.plans[0].calls[1][0][1] is shared_again
    first = torch.arange(8.0)
    second = torch.arange(8.0) + 2
    out_distinct = torch.empty(8)

    assert harness.launch(first, second, out_distinct) is out_distinct
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(_templates_of(harness.wrapped)) == 2
    again_first = torch.arange(8.0)
    again_second = torch.arange(8.0) + 3
    again_out = torch.empty(8)

    assert harness.launch(again_first, again_second, again_out) is again_out
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[1].calls) == 2
    assert harness.plans[1].calls[1][0][0] is again_first
    assert harness.plans[1].calls[1][0][1] is again_second
    shared_third = torch.arange(8.0) + 4
    out_third = torch.empty(8)

    assert harness.launch(shared_third, shared_third, out_third) is out_third
    assert (len(public_calls), len(harness.plans)) == (2, 2)
    assert len(harness.plans[0].calls) == 3
    assert [_templates_of(harness.wrapped)[0].alias_groups,
            _templates_of(harness.wrapped)[1].alias_groups] == [(0, 1, 2), (0, 0, 1)]


def test_static_template_empty_tensors_take_the_original_empty_launch(
    monkeypatch,
):
    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)

    for _ in range(2):
        x = torch.arange(8.0)
        empty_out = torch.empty(0)

        assert harness.launch(x, empty_out) is empty_out

    assert len(public_calls) == 2
    assert len(harness.plans) == 0
    assert _templates_of(harness.wrapped) == ()
    nonempty_x, nonempty_out = _contiguous_pair()

    assert harness.launch(nonempty_x, nonempty_out) is nonempty_out
    assert (len(public_calls), len(harness.plans)) == (3, 1)
    assert len(_templates_of(harness.wrapped)) == 1
    repeat_x, repeat_out = _contiguous_pair()

    assert harness.launch(repeat_x, repeat_out) is repeat_out
    assert (len(public_calls), len(harness.plans)) == (3, 1)
    assert len(harness.plans[0].calls) == 2
    another_x = torch.arange(8.0)
    another_empty = torch.empty(0)

    assert harness.launch(another_x, another_empty) is another_empty
    assert (len(public_calls), len(harness.plans)) == (4, 1)
    assert len(harness.plans[0].calls) == 2


def test_static_template_without_outputs_preserves_empty_input_launch(
    monkeypatch,
):
    abi = LaunchABI(
        public_args=("x", "out"),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x", access="read"),
            LaunchBinding(name="out", kind="tensor", source="out", access="write"),
        ),
    )
    harness = _make_launch(abi)
    public_calls = _spy_public(monkeypatch)
    first_x, first_out = _contiguous_pair()

    assert harness.launch(first_x, first_out) is None
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    second_x, second_out = _contiguous_pair()

    assert harness.launch(second_x, second_out) is None
    assert (len(public_calls), len(harness.plans)) == (1, 1)
    assert len(harness.plans[0].calls) == 2
    empty_x = torch.empty(0)
    nonempty_out = torch.empty(8)

    assert harness.launch(empty_x, nonempty_out) is None
    assert (len(public_calls), len(harness.plans)) == (2, 1)
    assert len(harness.plans[0].calls) == 2
    nonempty_x = torch.arange(8.0)
    empty_out = torch.empty(0)

    assert harness.launch(nonempty_x, empty_out) is None
    assert (len(public_calls), len(harness.plans)) == (3, 1)
    assert len(harness.plans[0].calls) == 2


def test_static_template_rejects_tensor_subclasses(monkeypatch):
    class _SubTensor(torch.Tensor):
        pass

    def subclass_pair():
        data = torch.arange(8.0)
        value = torch.Tensor._make_subclass(_SubTensor, data, False)

        return value, torch.empty(8)

    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)

    for _ in range(2):
        value, out = subclass_pair()

        assert type(value) is _SubTensor
        assert harness.launch(value, out) is out

    assert len(public_calls) == 2
    assert len(harness.plans) == 2
    assert _templates_of(harness.wrapped) == ()
    plain_x, plain_out = _contiguous_pair()

    assert harness.launch(plain_x, plain_out) is plain_out
    assert (len(public_calls), len(harness.plans)) == (3, 3)
    assert len(_templates_of(harness.wrapped)) == 1
    plain_x2, plain_out2 = _contiguous_pair()

    assert harness.launch(plain_x2, plain_out2) is plain_out2
    assert (len(public_calls), len(harness.plans)) == (3, 3)
    assert len(harness.plans[2].calls) == 2
    sub_x, sub_out = subclass_pair()

    assert harness.launch(sub_x, sub_out) is sub_out
    assert (len(public_calls), len(harness.plans)) == (4, 4)
    assert len(_templates_of(harness.wrapped)) == 1


def test_static_template_cache_is_bounded_to_four_signatures(monkeypatch):
    harness = _make_launch(_x_out_abi())
    public_calls = _spy_public(monkeypatch)

    for size in range(1, 9):
        x = torch.arange(size, dtype=torch.float32)
        out = torch.empty(size)

        assert harness.launch(x, out) is out

    assert (len(public_calls), len(harness.plans)) == (8, 8)
    templates = _templates_of(harness.wrapped)
    assert len(templates) == 4
    assert [template.tensors[0][1][0] for template in templates] == [5, 6, 7, 8]
    x = torch.arange(6.0)
    out = torch.empty(6)

    assert harness.launch(x, out) is out
    assert (len(public_calls), len(harness.plans)) == (8, 8)
    assert len(harness.plans[5].calls) == 2
    added_x = torch.arange(1.0)
    added_out = torch.empty(1)

    assert harness.launch(added_x, added_out) is added_out
    assert (len(public_calls), len(harness.plans)) == (9, 9)
    templates = _templates_of(harness.wrapped)
    assert len(templates) == 4
    assert [template.tensors[0][1][0] for template in templates] == [7, 8, 6, 1]
    again_x = torch.arange(1.0)
    again_out = torch.empty(1)

    assert harness.launch(again_x, again_out) is again_out
    assert (len(public_calls), len(harness.plans)) == (9, 9)
    evicted_x = torch.arange(5.0)
    evicted_out = torch.empty(5)

    assert harness.launch(evicted_x, evicted_out) is evicted_out
    assert (len(public_calls), len(harness.plans)) == (10, 10)
    assert len(_templates_of(harness.wrapped)) == 4
    assert [template.tensors[0][1][0] for template in _templates_of(harness.wrapped)] == [
        8,
        6,
        1,
        5,
    ]


def test_static_template_holds_no_tensor_and_reuses_after_round_is_collected(
    monkeypatch,
):
    abi = _x_out_abi()
    plans = []
    prepare_count = []

    def prepare_invocation(values, static_values, call_sources):
        plan = _RecordingPlan()
        plans.append(plan)
        prepare_count.append((static_values, call_sources))

        return plan

    wrapped = runtime._runtime_wrapper(
        lambda *values: None,
        abi,
        device_types=("cpu",),
        prepare_invocation=prepare_invocation,
        static_template=True,
    )
    launch = runtime._verified_runtime_launch(wrapped)
    public_calls = _spy_public(monkeypatch)
    first_x, first_out = _contiguous_pair()
    first_refs = weakref.ref(first_x), weakref.ref(first_out)

    assert launch(first_x, first_out) is first_out
    templates = _templates_of(wrapped)
    assert len(templates) == 1
    template = templates[0]
    assert template.prepared.owner_refs
    assert template.prepared.binding_plan is not None
    assert template.prepared.binding_plan.owner_refs
    assert len(plans) == 1
    assert len(prepare_count) == 1
    kept_plan = template.prepared.invocation_plan
    # Drop only test-side references to the first round and its plan records.
    plans.clear()
    prepare_count.clear()
    kept_plan.calls.clear()
    del first_x, first_out
    gc.collect()

    assert all(reference() is None for reference in first_refs)
    assert all(reference() is None for reference in template.prepared.owner_refs)
    assert all(
        reference() is None
        for reference in template.prepared.binding_plan.owner_refs
    )
    assert len(_templates_of(wrapped)) == 1
    second_x, second_out = _contiguous_pair()

    assert launch(second_x, second_out) is second_out
    assert len(public_calls) == 1
    assert len(_templates_of(wrapped)) == 1
    assert _templates_of(wrapped)[0].prepared.invocation_plan is kept_plan
    assert len(kept_plan.calls) == 1
    assert kept_plan.calls[0][0][0] is second_x
    assert kept_plan.calls[0][0][1] is second_out
    assert len(public_calls) == 1


class _FakeTuner:
    """Tuner double implementing the read-only ``peek_best`` contract."""

    def __init__(self, candidates, key_function, *, selected_index=0):
        self._funcs = tuple(candidates)
        self._best_func = {}
        self._key_function = key_function
        self._selected_index = selected_index
        self.calls = 0

    def _make_arg_key(self, args, kwargs):
        return self._key_function(args, kwargs)

    def peek_best(self, arg_key):
        return self._best_func.get(arg_key)

    def __call__(self, *args, **kwargs):
        self.calls += 1

        for candidate in self._funcs:
            candidate(*args, **kwargs)

        key = self._make_arg_key(args, kwargs)
        selected = self._funcs[self._selected_index]
        self._best_func[key] = selected

        return selected(*args, **kwargs)


def test_tuned_selected_path_uses_static_template_after_first_prepared(
    monkeypatch,
):
    abi = _x_out_abi()
    compilation = types.SimpleNamespace(
        launch_abi=abi,
        kernel=types.SimpleNamespace(tensors=()),
    )
    raw_calls = []
    prepared_plans = []

    def candidate(name):
        def raw_function(*values):
            raw_calls.append((name, values))

        def prepare_invocation(values, static_values, call_sources):
            plan = _RecordingPlan()
            prepared_plans.append((name, plan))

            return plan

        return runtime._runtime_wrapper(
            raw_function,
            abi,
            device_types=("cpu",),
            prepare_invocation=prepare_invocation,
            static_template=True,
        )

    first = candidate("first")
    second = candidate("second")
    tuner = _FakeTuner(
        (first, second),
        lambda args, kwargs: triton_materializer._triton_specialization_key(
            compilation,
            args,
            kwargs,
        ),
        selected_index=0,
    )
    handle = types.SimpleNamespace(_selected_tuning_candidate=None)
    public_calls = _spy_public(monkeypatch)
    launch = triton_materializer._tuned_runtime_launch(
        tuner,
        {first: {"id": "first"}, second: {"id": "second"}},
        handle,
        compilation,
    )
    bound_calls = []
    owner_ref_calls = []
    original_bound = runtime._bound_values
    original_owner_refs = runtime._runtime_owner_refs

    def counted_bound(*args, **kwargs):
        bound_calls.append(1)

        return original_bound(*args, **kwargs)

    def counted_owner_refs(*args, **kwargs):
        owner_ref_calls.append(1)

        return original_owner_refs(*args, **kwargs)

    monkeypatch.setattr(runtime, "_bound_values", counted_bound)
    monkeypatch.setattr(runtime, "_runtime_owner_refs", counted_owner_refs)
    first_x, first_out = _contiguous_pair()

    assert launch(first_x, first_out) is first_out
    assert tuner.calls == 1
    assert [name for name, _values in raw_calls] == ["first", "second", "first"]
    assert [name for name, _plan in prepared_plans] == ["first"]
    assert len(_templates_of(first)) == 1
    assert _templates_of(second) == ()
    assert handle._selected_tuning_candidate == {"id": "first"}
    first_plan = prepared_plans[0][1]
    assert len(first_plan.calls) == 0
    assert bound_calls and owner_ref_calls
    public_calls.clear()
    bound_calls.clear()
    owner_ref_calls.clear()
    second_x, second_out = _contiguous_pair()

    assert launch(second_x, second_out) is second_out
    assert len(public_calls) == 1
    assert not bound_calls
    assert not owner_ref_calls
    assert tuner.calls == 1
    assert [name for name, _values in raw_calls] == ["first", "second", "first"]
    assert [name for name, _plan in prepared_plans] == ["first"]
    assert len(first_plan.calls) == 1
    assert first_plan.calls[0][0][0] is second_x
    assert first_plan.calls[0][0][1] is second_out
    assert handle._selected_tuning_candidate == {"id": "first"}
    del first_x, first_out
    gc.collect()
    public_calls.clear()
    third_x, third_out = _contiguous_pair()

    assert launch(third_x, third_out) is third_out
    assert len(public_calls) == 1
    assert not bound_calls
    assert not owner_ref_calls
    assert tuner.calls == 1
    assert len(raw_calls) == 3
    assert len(prepared_plans) == 1
    assert len(first_plan.calls) == 2
    assert first_plan.calls[1][0][0] is third_x
    assert first_plan.calls[1][0][1] is third_out
    assert handle._selected_tuning_candidate == {"id": "first"}


def test_tuned_steady_bypass_requires_a_static_template_hit():
    """Unsupported tuned candidates must keep the original raw-dispatch path.

    Regression evidence on Iluvatar: bypassing AutoTuner for every cached
    candidate slowed addbmm (0.90x) and some non-static kernels.  ``peek_best``
    alone is therefore not enough; the bypass is allowed only when the selected
    candidate's guarded static template actually hits.
    """
    abi = _x_out_abi()
    compilation = types.SimpleNamespace(
        launch_abi=abi,
        kernel=types.SimpleNamespace(tensors=()),
    )
    raw_calls = []

    def plain(name):
        def candidate(x, out):
            raw_calls.append((name, x, out))

        return candidate

    first = plain("first")
    second = plain("second")
    tuner = _FakeTuner(
        (first, second),
        lambda args, kwargs: triton_materializer._triton_specialization_key(
            compilation,
            args,
            kwargs,
        ),
        selected_index=0,
    )
    handle = types.SimpleNamespace(_selected_tuning_candidate=None)
    launch = triton_materializer._tuned_runtime_launch(
        tuner,
        {first: {"id": "first"}, second: {"id": "second"}},
        handle,
        compilation,
    )
    first_x, first_out = _contiguous_pair()
    second_x, second_out = _contiguous_pair()

    assert launch(first_x, first_out) is None
    assert tuner.calls == 1
    assert [name for name, _x, _out in raw_calls] == ["first", "second", "first"]
    assert not hasattr(first, "_ninetoothed_try_static")

    # A cached selection without any static-template hit must not bypass the
    # tuner's original raw-dispatch behaviour.
    assert launch(second_x, second_out) is None
    assert tuner.calls == 2
    assert [name for name, _x, _out in raw_calls] == [
        "first",
        "second",
        "first",
        "first",
        "second",
        "first",
    ]
    assert raw_calls[-1][1] is second_x
    assert raw_calls[-1][2] is second_out


@pytest.mark.parametrize(
    "candidates",
    (
        pytest.param(
            (
                {
                    "id": "static-only",
                    "num_warps": 4,
                    "num_stages": 1,
                    "meta_parameters": {},
                    "private_meta_parameters": {},
                },
            ),
            id="single-candidate",
        ),
        pytest.param((), id="no-candidates"),
    ),
)
def test_materialize_bakes_real_plan_and_then_honors_static_template(
    candidates,
    tmp_path,
    monkeypatch,
):
    abi = LaunchABI(
        public_args=("x", "alpha", "out"),
        kernel_args=(
            LaunchBinding(name="x_ptr", kind="tensor", source="x", access="read"),
            LaunchBinding(name="out_ptr", kind="tensor", source="out", access="write"),
            LaunchBinding(name="n", kind="shape", source="x", dim=0),
            LaunchBinding(name="alpha", kind="scalar", source="alpha"),
        ),
        outputs=("out",),
    )
    grid_calls = []
    bound_calls = []

    class FakeKernel:
        def __getitem__(self, grid):
            grid_calls.append(grid)

            def bound(*args, **kwargs):
                bound_calls.append((args, kwargs))

                return None

            return bound

    kernel = FakeKernel()
    namespace = {"static_demo_kernel": kernel}
    source = "\n".join(
        (
            "def launch_static_demo("
            "x_ptr, out_ptr, n, alpha, "
            "_ninetoothed_num_warps=4, _ninetoothed_num_stages=1):",
            "    block = 32",
            "    grid = (n + block - 1,)",
            "    static_demo_kernel[grid](",
            "        x_ptr, out_ptr, n, alpha,",
            "        BLOCK=block,",
            "        num_warps=_ninetoothed_num_warps,",
            "        num_stages=_ninetoothed_num_stages,",
            "    )",
            "    return out_ptr",
        )
    )
    exec(compile(source, "<static-demo>", "exec"), namespace)
    launch_function = namespace["launch_static_demo"]
    compilation = types.SimpleNamespace(
        artifact=types.SimpleNamespace(
            kernel_name="static_demo",
            primary_source="",
            entrypoint="launch_static_demo",
            backend=types.SimpleNamespace(value="triton"),
            metadata={"target": {"device_types": ("cpu",)}},
        ),
        launch_abi=abi,
        launch_plan=types.SimpleNamespace(tuning_candidates=candidates),
        kernel=types.SimpleNamespace(tensors=()),
    )

    class FakeHandle:
        def __init__(self, compilation, kernel, launch, source):
            del compilation, kernel, source
            self._launch = launch
            self._tuner = None
            self._selected_tuning_candidate = None

        def __call__(self, *args, **kwargs):
            return self._launch(*args, **kwargs)

    monkeypatch.setattr(runtime, "Handle", FakeHandle)
    monkeypatch.setattr(triton_materializer, "_ensure_c_compiler", lambda: None)
    monkeypatch.setattr(
        triton_materializer,
        "compilation_cache_key",
        lambda compilation: "static-demo",
    )
    monkeypatch.setattr(
        triton_materializer,
        "write_source",
        lambda *args, **kwargs: tmp_path / "static_demo.py",
    )
    monkeypatch.setattr(
        runtime,
        "import_python_module",
        lambda source: types.SimpleNamespace(
            launch_static_demo=launch_function,
            static_demo_kernel=kernel,
        ),
    )
    monkeypatch.setattr(triton_materializer, "TRITON_CACHE_DIR", tmp_path / "cache")
    handle = triton_materializer._materialize(compilation)
    public_calls = _spy_public(monkeypatch)
    first_x = torch.arange(8.0)
    first_out = torch.empty(8)

    assert handle(first_x, 3, first_out) is first_out
    assert len(public_calls) == 1
    assert grid_calls == [(39,)]
    assert len(bound_calls) == 1
    first_args, first_kwargs = bound_calls[0]
    assert first_args[0] is first_x
    assert first_args[1] is first_out
    assert first_args[2:] == (8, 3)
    assert first_kwargs == {"BLOCK": 32, "num_warps": 4, "num_stages": 1}
    assert len(_templates_of(handle._launch)) == 1
    second_x = torch.arange(8.0) + 1
    second_out = torch.empty(8)

    assert handle(second_x, 3, second_out) is second_out
    assert len(public_calls) == 1
    assert grid_calls == [(39,)]
    assert len(bound_calls) == 2
    second_args, second_kwargs = bound_calls[1]
    assert second_args[0] is second_x
    assert second_args[1] is second_out
    assert second_args[2:] == (8, 3)
    assert second_kwargs == first_kwargs
    assert second_x.data_ptr() != first_x.data_ptr()
    assert second_out.data_ptr() != first_out.data_ptr()
    third_x = torch.arange(8.0) + 2
    third_out = torch.empty(8)

    assert handle(third_x, 5, third_out) is third_out
    assert len(public_calls) == 2
    assert grid_calls == [(39,), (39,)]
    assert len(bound_calls) == 3
    third_args, _third_kwargs = bound_calls[2]
    assert third_args[0] is third_x
    assert third_args[1] is third_out
    assert third_args[2:] == (8, 5)
    assert len(_templates_of(handle._launch)) == 2
    fourth_x = torch.arange(8.0) + 3
    fourth_out = torch.empty(8)

    assert handle(fourth_x, 5, fourth_out) is fourth_out
    assert len(public_calls) == 2
    assert grid_calls == [(39,), (39,)]
    assert len(bound_calls) == 4
    fourth_args, fourth_kwargs = bound_calls[3]
    assert fourth_args[0] is fourth_x
    assert fourth_args[1] is fourth_out
    assert fourth_args[2:] == (8, 5)
    assert fourth_kwargs == first_kwargs
