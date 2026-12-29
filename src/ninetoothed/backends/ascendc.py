"""AscendC backend: multi-core AIV schedule specialization and SSA emission."""

from collections.abc import Mapping
from dataclasses import replace

from ninetoothed.backends.core import Backend, Capability, Target
from ninetoothed.backends.emitters.analysis import walk_ops
from ninetoothed.backends.emitters.ascendc import emit
from ninetoothed.backends.toolchain import normalize_ascendc_arch
from ninetoothed.compiler.passes import OptimizeSchedule
from ninetoothed.naming import remove_prefixes


class AscendCBackend(Backend):
    name = Target.ASCENDC
    supported_options = frozenset({"arch"})
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Scalar SSA tasks compiled by local CCEC and launched on the current NPU stream; multi-block AIV executor; atomic updates are rejected.",
        ),
    )

    def normalize_options(self, options):
        result = dict(super().normalize_options(options))
        result["arch"] = normalize_ascendc_arch(result.get("arch", "native"))

        return result

    def prepare_for_emission(self, kernel):
        from ninetoothed.compiler.specialization import specialize_schedule_tiles

        return specialize_schedule_tiles(kernel)

    def emit(self, kernel):
        return emit(kernel)


def _snap_domain_value(target_val: int, domain: Mapping) -> int:
    lower = int(domain.get("lower", target_val))
    upper = int(domain.get("upper", target_val))
    clamped = max(lower, min(target_val, upper))

    if not domain.get("power_of_two"):
        return clamped

    power = 1

    while power < lower:
        power <<= 1

    best = power

    while power <= upper:
        if power <= clamped:
            best = power
        else:
            break

        power <<= 1

    return best


class AscendCOptimizeSchedule(OptimizeSchedule):
    name = "ssa.ascendc.optimize_schedule"
    supported_backends = (Target.ASCENDC,)

    def run(self, program, context):
        program = super().run(program, context)
        meta_domains = dict(context.kernel_metadata.get("meta_domains") or {})

        if not meta_domains:
            return program

        if any("named_layout" in (spec.attrs or {}) for spec in context.tensors):
            return program

        meta_defaults = dict(context.kernel_metadata.get("meta_defaults") or {})
        bound_meta = dict(context.kernel_metadata.get("bound_meta") or {})
        schedule = dict(program.metadata.get("schedule") or {})
        tile = dict(schedule.get("tile") or {})
        has_dot = schedule.get("granularity") == "blocked-linalg" or any(
            op.opcode in {"linalg.dot", "linalg.matmul"}
            for block in program.blocks
            for op in walk_ops(block.operations)
        )

        changed = False

        for symbol, domain in meta_domains.items():
            if symbol in bound_meta or not isinstance(domain, Mapping):
                continue

            if domain.get("scope") == "hard_layout":
                continue

            tile_key = remove_prefixes(symbol).lower().replace("block_size_", "block_")

            if tile_key in tile:
                continue

            default_val = int(meta_defaults.get(symbol, domain.get("default", 64)))
            chosen = (
                _snap_domain_value(32, domain)
                if has_dot
                else _snap_domain_value(default_val, domain)
            )
            tile[tile_key] = chosen
            changed = True

        if not changed:
            return program

        new_schedule = schedule | {"tile": tile}

        return replace(
            program,
            metadata=dict(program.metadata) | {"schedule": new_schedule},
        )

    def optimization_policy(self, backend, analysis, schedule):
        return {}


def register_ssa_passes(registry):
    from ninetoothed.backends.registry import register_pass_bundle

    register_pass_bundle(
        registry, backend=Target.ASCENDC, optimize_schedule=AscendCOptimizeSchedule
    )
