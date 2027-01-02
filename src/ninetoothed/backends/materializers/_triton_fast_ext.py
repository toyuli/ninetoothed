"""Optional C++ vectorcall fast-path launcher for NineToothed Triton handles.

Compiles a lightweight CPython extension once into NineToothed's cache directory
and exposes a ``Handle`` subclass implementing ``Py_TPFLAGS_HAVE_VECTORCALL``.
Steady-state positional calls validate tensor metadata directly via ``THPVariable``
and invoke Triton's compiled C launcher without intermediate Python frame, tuple,
``torch.Size``, or ``HpccLauncher``/``CudaLauncher`` wrapper overhead.  Any
mismatch, active runtime hook, non-plain tensor, storage overlap, or persistent
buffer repeat falls back transparently to the authoritative Python launch path.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import sysconfig

from ninetoothed.compiler.cache import (
    CACHE_DIR,
    TOOLCHAIN_LOCK_DIR,
    cache_lock,
)

_EXT_SCHEMA_VERSION = "v6"
_CPP_SOURCE = r'''
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>
#if !defined(USE_CUDA) && !defined(USE_ROCM) && !defined(USE_HPCC)
#define USE_CUDA 1
#endif
#include <torch/csrc/autograd/python_variable.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace {

enum ScalarMatchKind : int {
    SCALAR_EXACT_OBJ = 0,
    SCALAR_INT64 = 1,
    SCALAR_FLOAT_BITS = 2,
    SCALAR_RICHEQ = 3,
};

struct TensorRule {
    int pos = 0;
    int ndim = 0;
    c10::ScalarType dtype = c10::ScalarType::Float;
    c10::Device device{c10::kCPU};
    bool strict_contig = true;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    int align_mode = 0;  // 0: any, 1: 16B aligned & non-null, -1: unaligned
};

struct ScalarRule {
    int pos = 0;
    ScalarMatchKind kind = SCALAR_EXACT_OBJ;
    PyTypeObject* py_type = nullptr;
    PyObject* expected_obj = nullptr;
    long long int_val = 0;
    uint64_t float_bits = 0;
};

struct OverlapPair {
    int w_pos = 0;
    int r_pos = 0;
    uint64_t w_bytes = 0;
    uint64_t r_bytes = 0;
};

struct GlobalGuard {
    PyObject* dict_obj = nullptr;
    PyObject* key_obj = nullptr;
    PyObject* expected_val = nullptr;
};

struct FastMonoPlan {
    FastMonoPlan* next = nullptr;
    PyObject* plan_tag = nullptr;

    int n_public = 0;
    c10::Device exp_dev{c10::kCPU};
    PyObject* exp_dev_pylong = nullptr;
    PyObject* get_stream_fn = nullptr;

    bool is_v33 = true;
    PyObject* triton_kernel = nullptr;
    PyObject* knobs_rt = nullptr;
    PyObject* knobs_comp = nullptr;
    PyObject* ck_cls = nullptr;
    PyObject* orig_enter_hook = nullptr;
    PyObject* orig_exit_hook = nullptr;
    PyObject* enter_calls = nullptr;
    PyObject* exit_calls = nullptr;
    std::vector<GlobalGuard> used_globals;

    PyObject* guard_id_box = nullptr;
    PyObject* force_box = nullptr;

    std::vector<TensorRule> tensor_rules;
    std::vector<ScalarRule> scalar_rules;
    std::vector<OverlapPair> overlaps;

    bool has_tracking = false;
    bool has_prev_ids = false;
    std::vector<const PyObject*> prev_tensor_objs;
    std::vector<int> track_positions;
    std::vector<PyObject*> track_wrefs;

    PyObject* c_launch_callable = nullptr;
    PyCFunction direct_cfunc = nullptr;
    PyObject* direct_cfunc_self = nullptr;
    PyObject* call_tuple = nullptr;
    int stream_slot = 3;
    std::vector<std::pair<int, int>> dynamic_slots;

    PyObject* sel_cand = nullptr;
    int return_pos = -1;

    ~FastMonoPlan() {
        Py_XDECREF(plan_tag);
        Py_XDECREF(exp_dev_pylong);
        Py_XDECREF(get_stream_fn);
        Py_XDECREF(triton_kernel);
        Py_XDECREF(knobs_rt);
        Py_XDECREF(knobs_comp);
        Py_XDECREF(ck_cls);
        Py_XDECREF(orig_enter_hook);
        Py_XDECREF(orig_exit_hook);
        Py_XDECREF(enter_calls);
        Py_XDECREF(exit_calls);
        for (auto& g : used_globals) {
            Py_XDECREF(g.dict_obj);
            Py_XDECREF(g.key_obj);
            Py_XDECREF(g.expected_val);
        }
        for (auto& sr : scalar_rules) {
            Py_XDECREF(reinterpret_cast<PyObject*>(sr.py_type));
            Py_XDECREF(sr.expected_obj);
        }
        Py_XDECREF(guard_id_box);
        Py_XDECREF(force_box);
        for (PyObject* w : track_wrefs) {
            Py_XDECREF(w);
        }
        Py_XDECREF(c_launch_callable);
        Py_XDECREF(call_tuple);
        Py_XDECREF(sel_cand);
    }
};

struct FastHandleExtras {
    vectorcallfunc vectorcall = nullptr;
    PyObject* expected_launch = nullptr;
    PyObject* current_sel_cand = nullptr;
    FastMonoPlan* plans_head = nullptr;
    int plan_count = 0;
};

static PyTypeObject* g_base_handle_type = nullptr;
static PyTypeObject* g_fast_handle_type = nullptr;
static Py_ssize_t g_extras_offset = 0;

static PyObject* g_str_launch = nullptr;
static PyObject* g_str_debug = nullptr;
static PyObject* g_str_pre_run_hooks = nullptr;
static PyObject* g_str_launch_enter_hook = nullptr;
static PyObject* g_str_launch_exit_hook = nullptr;
static PyObject* g_str_instrumentation_mode = nullptr;
static PyObject* g_str_selected_tuning_candidate = nullptr;

static constexpr int kMaxPlansPerHandle = 8;

inline FastHandleExtras* get_extras(PyObject* self) {
    return reinterpret_cast<FastHandleExtras*>(reinterpret_cast<char*>(self) + g_extras_offset);
}

inline bool attr_is_truthy(PyObject* obj, PyObject* attr_name) {
    PyObject* val = PyObject_GetAttr(obj, attr_name);
    if (C10_UNLIKELY(val == nullptr)) {
        PyErr_Clear();
        return true;
    }
    int truth = PyObject_IsTrue(val);
    Py_DECREF(val);
    if (C10_UNLIKELY(truth < 0)) {
        PyErr_Clear();
        return true;
    }
    return truth != 0;
}

inline bool attr_is_identical(PyObject* obj, PyObject* attr_name, PyObject* expected) {
    PyObject* val = PyObject_GetAttr(obj, attr_name);
    if (C10_UNLIKELY(val == nullptr)) {
        PyErr_Clear();
        return false;
    }
    bool same = (val == expected);
    Py_DECREF(val);
    return same;
}

inline bool check_outer_triton_guards(const FastMonoPlan* plan) {
    c10::impl::VirtualGuardImpl dev_guard(plan->exp_dev.type());
    if (C10_UNLIKELY(dev_guard.getDevice() != plan->exp_dev)) {
        return false;
    }
    if (C10_UNLIKELY(attr_is_truthy(plan->triton_kernel, g_str_debug))) {
        return false;
    }
    if (C10_UNLIKELY(attr_is_truthy(plan->triton_kernel, g_str_pre_run_hooks))) {
        return false;
    }
    if (plan->is_v33) {
        if (C10_UNLIKELY(!attr_is_identical(plan->knobs_rt, g_str_launch_enter_hook, plan->orig_enter_hook))) {
            return false;
        }
        if (plan->enter_calls != nullptr && C10_UNLIKELY(PyList_GET_SIZE(plan->enter_calls) != 0)) {
            return false;
        }
        if (C10_UNLIKELY(!attr_is_identical(plan->knobs_rt, g_str_launch_exit_hook, plan->orig_exit_hook))) {
            return false;
        }
        if (plan->exit_calls != nullptr && C10_UNLIKELY(PyList_GET_SIZE(plan->exit_calls) != 0)) {
            return false;
        }
        if (C10_UNLIKELY(attr_is_truthy(plan->knobs_rt, g_str_debug))) {
            return false;
        }
        if (C10_UNLIKELY(attr_is_truthy(plan->knobs_comp, g_str_instrumentation_mode))) {
            return false;
        }
    } else {
        if (C10_UNLIKELY(!attr_is_identical(plan->ck_cls, g_str_launch_enter_hook, plan->orig_enter_hook))) {
            return false;
        }
        if (plan->enter_calls != nullptr && C10_UNLIKELY(PyList_GET_SIZE(plan->enter_calls) != 0)) {
            return false;
        }
        if (C10_UNLIKELY(!attr_is_identical(plan->ck_cls, g_str_launch_exit_hook, plan->orig_exit_hook))) {
            return false;
        }
        if (plan->exit_calls != nullptr && C10_UNLIKELY(PyList_GET_SIZE(plan->exit_calls) != 0)) {
            return false;
        }
    }
    for (const auto& g : plan->used_globals) {
        PyObject* cur = PyDict_GetItemWithError(g.dict_obj, g.key_obj);
        if (C10_UNLIKELY(cur == nullptr)) {
            PyErr_Clear();
            return false;
        }
        if (cur != g.expected_val) {
            int eq = PyObject_RichCompareBool(cur, g.expected_val, Py_EQ);
            if (eq != 1) {
                if (eq < 0) PyErr_Clear();
                return false;
            }
        }
    }
    return true;
}

inline PyObject* fallback_to_python_launch(PyObject* self, FastHandleExtras* extras, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    PyObject* dict_ptr = *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(self) + g_base_handle_type->tp_dictoffset);
    PyObject* launch_fn = nullptr;
    if (C10_LIKELY(dict_ptr != nullptr && PyDict_CheckExact(dict_ptr))) {
        launch_fn = PyDict_GetItemWithError(dict_ptr, g_str_launch);
        if (launch_fn != nullptr) {
            Py_INCREF(launch_fn);
        } else {
            PyErr_Clear();
        }
    }
    if (C10_UNLIKELY(launch_fn == nullptr)) {
        launch_fn = PyObject_GetAttr(self, g_str_launch);
        if (launch_fn == nullptr) {
            return nullptr;
        }
    }
    PyObject* res = PyObject_Vectorcall(launch_fn, args, nargsf, kwnames);
    Py_DECREF(launch_fn);
    return res;
}

static PyObject* FastHandle_vectorcall(PyObject* self, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    FastHandleExtras* extras = get_extras(self);
    FastMonoPlan* head = extras->plans_head;
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);

    if (C10_UNLIKELY(head == nullptr || kwnames != nullptr || extras->expected_launch == nullptr)) {
        return fallback_to_python_launch(self, extras, args, nargsf, kwnames);
    }

    // Verify self._launch has not been externally monkeypatched.
    PyObject* dict_ptr = *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(self) + g_base_handle_type->tp_dictoffset);
    if (C10_UNLIKELY(dict_ptr == nullptr || !PyDict_CheckExact(dict_ptr))) {
        return fallback_to_python_launch(self, extras, args, nargsf, kwnames);
    }
    PyObject* cur_launch = PyDict_GetItemWithError(dict_ptr, g_str_launch);
    if (C10_UNLIKELY(cur_launch != extras->expected_launch)) {
        if (cur_launch == nullptr) PyErr_Clear();
        return fallback_to_python_launch(self, extras, args, nargsf, kwnames);
    }

    uintptr_t ptrs[32];
    FastMonoPlan* prev = nullptr;
    for (FastMonoPlan* plan = head; plan != nullptr; prev = plan, plan = plan->next) {
        if (nargs != plan->n_public) {
            continue;
        }

        bool matched = true;
        for (const auto& r : plan->tensor_rules) {
            PyObject* obj = args[r.pos];
            if (C10_UNLIKELY(!THPVariable_CheckExact(obj))) {
                return PyObject_Vectorcall(cur_launch, args, nargsf, kwnames);
            }
            const at::Tensor& t = THPVariable_Unpack(obj);
            if (t.scalar_type() != r.dtype || t.device() != r.device || t.dim() != r.ndim) {
                matched = false;
                break;
            }
            auto sz = t.sizes();
            for (int d = 0; d < r.ndim; ++d) {
                if (sz[d] != r.shape[d]) {
                    matched = false;
                    break;
                }
            }
            if (!matched) break;

            if (r.ndim > 0) {
                if (r.strict_contig) {
                    if (!t.is_contiguous()) {
                        matched = false;
                        break;
                    }
                } else {
                    auto st = t.strides();
                    for (int d = 0; d < r.ndim; ++d) {
                        if (st[d] != r.strides[d]) {
                            matched = false;
                            break;
                        }
                    }
                    if (!matched) break;
                }
            }

            uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
            if (r.align_mode == 1) {
                if (p == 0 || (p & 15ULL) != 0) {
                    matched = false;
                    break;
                }
            } else if (r.align_mode == -1) {
                if ((p & 15ULL) == 0) {
                    matched = false;
                    break;
                }
            }
            if (r.pos < 32) {
                ptrs[r.pos] = p;
            }
        }
        if (!matched) continue;

        for (const auto& sr : plan->scalar_rules) {
            PyObject* obj = args[sr.pos];
            if (Py_TYPE(obj) != sr.py_type) {
                matched = false;
                break;
            }
            if (sr.kind == SCALAR_EXACT_OBJ) {
                if (obj != sr.expected_obj) {
                    matched = false;
                    break;
                }
            } else if (sr.kind == SCALAR_INT64) {
                int ovf = 0;
                long long iv = PyLong_AsLongLongAndOverflow(obj, &ovf);
                if (ovf != 0 || iv != sr.int_val) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    matched = false;
                    break;
                }
            } else if (sr.kind == SCALAR_FLOAT_BITS) {
                double dv = PyFloat_AS_DOUBLE(obj);
                uint64_t bits = 0;
                std::memcpy(&bits, &dv, sizeof(uint64_t));
                if (bits != sr.float_bits) {
                    matched = false;
                    break;
                }
            } else {
                int eq = PyObject_RichCompareBool(obj, sr.expected_obj, Py_EQ);
                if (eq != 1) {
                    if (eq < 0) PyErr_Clear();
                    matched = false;
                    break;
                }
            }
        }
        if (!matched) continue;

        for (const auto& ov : plan->overlaps) {
            uintptr_t pw = ptrs[ov.w_pos];
            uintptr_t pr = ptrs[ov.r_pos];
            if (C10_UNLIKELY(pw < pr + ov.r_bytes && pr < pw + ov.w_bytes)) {
                return PyObject_Vectorcall(cur_launch, args, nargsf, kwnames);
            }
        }

        if (C10_UNLIKELY(!check_outer_triton_guards(plan))) {
            return PyObject_Vectorcall(cur_launch, args, nargsf, kwnames);
        }

        // Matched! Query raw stream handle from Triton's active C driver.
        PyObject* stream_obj = PyObject_CallOneArg(plan->get_stream_fn, plan->exp_dev_pylong);
        if (C10_UNLIKELY(stream_obj == nullptr)) {
            return nullptr;
        }

        PyObject* launch_res = nullptr;
        if (C10_LIKELY(plan->direct_cfunc != nullptr && Py_REFCNT(plan->call_tuple) == 1)) {
            PyObject* old_stream = PyTuple_GET_ITEM(plan->call_tuple, plan->stream_slot);
            if (old_stream != stream_obj) {
                PyTuple_SET_ITEM(plan->call_tuple, plan->stream_slot, stream_obj);
                Py_DECREF(old_stream);
            } else {
                Py_DECREF(stream_obj);
            }
            for (const auto& sp : plan->dynamic_slots) {
                PyObject* new_arg = args[sp.first];
                PyObject* old_arg = PyTuple_GET_ITEM(plan->call_tuple, sp.second);
                Py_INCREF(new_arg);
                PyTuple_SET_ITEM(plan->call_tuple, sp.second, new_arg);
                Py_DECREF(old_arg);
            }
            launch_res = plan->direct_cfunc(plan->direct_cfunc_self, plan->call_tuple);
            // Immediately release tensor references from call_tuple so output tensors can be recycled cleanly.
            for (const auto& sp : plan->dynamic_slots) {
                PyObject* held_arg = PyTuple_GET_ITEM(plan->call_tuple, sp.second);
                Py_INCREF(Py_None);
                PyTuple_SET_ITEM(plan->call_tuple, sp.second, Py_None);
                Py_DECREF(held_arg);
            }
        } else {
            Py_ssize_t tup_len = PyTuple_GET_SIZE(plan->call_tuple);
            std::vector<PyObject*> stack_args(static_cast<size_t>(tup_len));
            for (Py_ssize_t i = 0; i < tup_len; ++i) {
                stack_args[static_cast<size_t>(i)] = PyTuple_GET_ITEM(plan->call_tuple, i);
            }
            stack_args[static_cast<size_t>(plan->stream_slot)] = stream_obj;
            for (const auto& sp : plan->dynamic_slots) {
                stack_args[static_cast<size_t>(sp.second)] = args[sp.first];
            }
            launch_res = PyObject_Vectorcall(
                plan->c_launch_callable,
                stack_args.data(),
                static_cast<size_t>(tup_len),
                nullptr
            );
            Py_DECREF(stream_obj);
        }

        if (C10_UNLIKELY(launch_res == nullptr)) {
            return nullptr;
        }
        Py_DECREF(launch_res);

        if (plan->sel_cand != nullptr && extras->current_sel_cand != plan->sel_cand) {
            if (C10_UNLIKELY(PyDict_SetItem(dict_ptr, g_str_selected_tuning_candidate, plan->sel_cand) < 0)) {
                return nullptr;
            }
            Py_INCREF(plan->sel_cand);
            Py_XSETREF(extras->current_sel_cand, plan->sel_cand);
        }

        if (prev != nullptr) {
            prev->next = plan->next;
            plan->next = extras->plans_head;
            extras->plans_head = plan;
        }

        if (plan->return_pos >= 0) {
            PyObject* ret = args[plan->return_pos];
            Py_INCREF(ret);
            return ret;
        }
        Py_RETURN_NONE;
    }

    return PyObject_Vectorcall(cur_launch, args, nargsf, kwnames);
}

static void clear_handle_plans(FastHandleExtras* extras) {
    FastMonoPlan* cur = extras->plans_head;
    extras->plans_head = nullptr;
    extras->plan_count = 0;
    while (cur != nullptr) {
        FastMonoPlan* nxt = cur->next;
        delete cur;
        cur = nxt;
    }
}

static PyObject* FastHandle_new(PyTypeObject* subtype, PyObject* /*args*/, PyObject* /*kwds*/) {
    PyObject* obj = subtype->tp_alloc(subtype, 0);
    if (obj == nullptr) {
        return nullptr;
    }
    FastHandleExtras* extras = get_extras(obj);
    new (extras) FastHandleExtras();
    extras->vectorcall = FastHandle_vectorcall;
    return obj;
}

static int FastHandle_traverse(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    FastHandleExtras* extras = get_extras(self);
    Py_VISIT(extras->expected_launch);
    Py_VISIT(extras->current_sel_cand);
    for (FastMonoPlan* p = extras->plans_head; p != nullptr; p = p->next) {
        Py_VISIT(p->plan_tag);
        Py_VISIT(p->triton_kernel);
        Py_VISIT(p->knobs_rt);
        Py_VISIT(p->knobs_comp);
        Py_VISIT(p->ck_cls);
        Py_VISIT(p->orig_enter_hook);
        Py_VISIT(p->orig_exit_hook);
        Py_VISIT(p->enter_calls);
        Py_VISIT(p->exit_calls);
        Py_VISIT(p->guard_id_box);
        Py_VISIT(p->force_box);
        Py_VISIT(p->c_launch_callable);
        Py_VISIT(p->call_tuple);
        Py_VISIT(p->sel_cand);
        for (PyObject* w : p->track_wrefs) {
            Py_VISIT(w);
        }
    }
    PyObject** dictptr = _PyObject_GetDictPtr(self);
    if (dictptr != nullptr) {
        Py_VISIT(*dictptr);
    }
    return 0;
}

static int FastHandle_clear(PyObject* self) {
    FastHandleExtras* extras = get_extras(self);
    clear_handle_plans(extras);
    Py_CLEAR(extras->expected_launch);
    Py_CLEAR(extras->current_sel_cand);
    PyObject** dictptr = _PyObject_GetDictPtr(self);
    if (dictptr != nullptr) {
        Py_CLEAR(*dictptr);
    }
    return 0;
}

static void FastHandle_dealloc(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    PyObject_GC_UnTrack(self);
    if (tp->tp_weaklistoffset > 0) {
        PyObject_ClearWeakRefs(self);
    }
    FastHandleExtras* extras = get_extras(self);
    clear_handle_plans(extras);
    Py_CLEAR(extras->expected_launch);
    Py_CLEAR(extras->current_sel_cand);
    extras->~FastHandleExtras();
    PyObject** dictptr = _PyObject_GetDictPtr(self);
    if (dictptr != nullptr) {
        Py_CLEAR(*dictptr);
    }
    tp->tp_free(self);
    Py_DECREF(tp);
}

static PyMemberDef FastHandle_members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, 0, READONLY, nullptr},
    {nullptr, 0, 0, 0, nullptr}
};

static PyType_Slot FastHandle_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(FastHandle_dealloc)},
    {Py_tp_call, reinterpret_cast<void*>(PyVectorcall_Call)},
    {Py_tp_traverse, reinterpret_cast<void*>(FastHandle_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(FastHandle_clear)},
    {Py_tp_members, reinterpret_cast<void*>(FastHandle_members)},
    {Py_tp_new, reinterpret_cast<void*>(FastHandle_new)},
    {Py_tp_free, reinterpret_cast<void*>(PyObject_GC_Del)},
    {0, nullptr}
};

static inline bool is_fast_handle_instance(PyObject* obj) {
    return obj != nullptr && Py_TYPE(obj)->tp_dealloc == FastHandle_dealloc;
}

static PyObject* py_init_handle_type(PyObject*, PyObject* base_obj) {
    if (g_fast_handle_type != nullptr &&
        reinterpret_cast<PyObject*>(g_base_handle_type) == base_obj) {
        Py_INCREF(g_fast_handle_type);
        return reinterpret_cast<PyObject*>(g_fast_handle_type);
    }
    if (!PyType_Check(base_obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected Handle class.");
        return nullptr;
    }
    auto* base_tp = reinterpret_cast<PyTypeObject*>(base_obj);
    if (base_tp->tp_itemsize != 0 || base_tp->tp_dictoffset <= 0) {
        PyErr_SetString(PyExc_TypeError, "Unsupported Handle layout.");
        return nullptr;
    }

    Py_CLEAR(g_fast_handle_type);
    Py_CLEAR(g_base_handle_type);

    Py_ssize_t align = static_cast<Py_ssize_t>(alignof(FastHandleExtras));
    g_extras_offset = (base_tp->tp_basicsize + align - 1) & ~(align - 1);
    Py_ssize_t vec_offset = g_extras_offset + static_cast<Py_ssize_t>(offsetof(FastHandleExtras, vectorcall));
    FastHandle_members[0].offset = vec_offset;

    PyType_Spec spec = {
        "ninetoothed._triton_fast_ext.TritonFastHandle",
        static_cast<int>(g_extras_offset + static_cast<Py_ssize_t>(sizeof(FastHandleExtras))),
        0,
        Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC,
        FastHandle_slots
    };

    PyObject* bases = PyTuple_Pack(1, base_obj);
    if (bases == nullptr) {
        return nullptr;
    }

    Py_INCREF(base_tp);
    g_base_handle_type = base_tp;

    PyObject* created = PyType_FromSpecWithBases(&spec, bases);
    Py_DECREF(bases);
    if (created == nullptr) {
        Py_CLEAR(g_base_handle_type);
        return nullptr;
    }

    auto* fast_tp = reinterpret_cast<PyTypeObject*>(created);
    fast_tp->tp_vectorcall_offset = vec_offset;
    fast_tp->tp_flags |= Py_TPFLAGS_HAVE_VECTORCALL;
    g_fast_handle_type = fast_tp;
    Py_INCREF(g_fast_handle_type);
    return created;
}

static PyObject* py_bind_expected_launch(PyObject*, PyObject* args) {
    PyObject *handle_obj, *launch_obj;
    if (!PyArg_ParseTuple(args, "OO", &handle_obj, &launch_obj)) {
        return nullptr;
    }
    if (!is_fast_handle_instance(handle_obj)) {
        Py_RETURN_FALSE;
    }
    FastHandleExtras* extras = get_extras(handle_obj);
    clear_handle_plans(extras);
    Py_INCREF(launch_obj);
    Py_XSETREF(extras->expected_launch, launch_obj);
    Py_RETURN_TRUE;
}

static PyObject* py_register_plan(PyObject*, PyObject* args) {
    PyObject *handle_obj, *spec_dict;
    if (!PyArg_ParseTuple(args, "OO!", &handle_obj, &PyDict_Type, &spec_dict)) {
        return nullptr;
    }
    if (!is_fast_handle_instance(handle_obj)) {
        Py_RETURN_FALSE;
    }
    FastHandleExtras* extras = get_extras(handle_obj);

    PyObject* plan_tag = PyDict_GetItemString(spec_dict, "plan_tag");
    if (plan_tag != nullptr) {
        for (FastMonoPlan* p = extras->plans_head; p != nullptr; p = p->next) {
            if (p->plan_tag != nullptr && PyObject_RichCompareBool(p->plan_tag, plan_tag, Py_EQ) == 1) {
                Py_RETURN_TRUE;
            }
        }
        if (PyErr_Occurred()) PyErr_Clear();
    }

    if (extras->plan_count >= kMaxPlansPerHandle) {
        // Drop oldest tail plan to make room.
        FastMonoPlan* cur = extras->plans_head;
        FastMonoPlan* prev = nullptr;
        while (cur != nullptr && cur->next != nullptr) {
            prev = cur;
            cur = cur->next;
        }
        if (cur != nullptr) {
            if (prev != nullptr) prev->next = nullptr;
            else extras->plans_head = nullptr;
            delete cur;
            extras->plan_count--;
        }
    }

    auto borrow_req = [&](const char* key) -> PyObject* {
        return PyDict_GetItemString(spec_dict, key);
    };

    PyObject* sample_args = borrow_req("sample_args");
    PyObject* tensor_rules_py = borrow_req("tensor_rules");
    PyObject* scalar_rules_py = borrow_req("scalar_rules");
    PyObject* overlaps_py = borrow_req("overlaps");
    PyObject* track_pos_py = borrow_req("track_positions");
    PyObject* guard_id_box = borrow_req("guard_id_box");
    PyObject* force_box = borrow_req("force_box");
    PyObject* c_launch_callable = borrow_req("c_launch_callable");
    PyObject* call_template_py = borrow_req("call_template");
    PyObject* get_stream_fn = borrow_req("get_stream_fn");
    PyObject* triton_kernel = borrow_req("triton_kernel");

    if (!sample_args || !PyTuple_Check(sample_args) ||
        !tensor_rules_py || !PySequence_Check(tensor_rules_py) ||
        !scalar_rules_py || !PySequence_Check(scalar_rules_py) ||
        !overlaps_py || !PySequence_Check(overlaps_py) ||
        !track_pos_py || !PySequence_Check(track_pos_py) ||
        !guard_id_box || !PyList_CheckExact(guard_id_box) ||
        !force_box || !PyList_CheckExact(force_box) ||
        !c_launch_callable || !call_template_py || !PyList_Check(call_template_py) ||
        !get_stream_fn || !triton_kernel) {
        Py_RETURN_FALSE;
    }

    auto* plan = new FastMonoPlan();
    if (plan_tag) {
        Py_INCREF(plan_tag);
        plan->plan_tag = plan_tag;
    }
    plan->n_public = static_cast<int>(PyTuple_GET_SIZE(sample_args));
    plan->is_v33 = PyObject_IsTrue(borrow_req("is_v33")) == 1;
    int exp_dev_idx = static_cast<int>(PyLong_AsLong(borrow_req("exp_dev")));
    plan->exp_dev_pylong = PyLong_FromLong(exp_dev_idx);

    Py_INCREF(get_stream_fn);
    plan->get_stream_fn = get_stream_fn;
    Py_INCREF(triton_kernel);
    plan->triton_kernel = triton_kernel;

    auto inc_opt = [&](const char* key) -> PyObject* {
        PyObject* o = borrow_req(key);
        if (o != nullptr && o != Py_None) {
            Py_INCREF(o);
            return o;
        }
        return nullptr;
    };
    plan->knobs_rt = inc_opt("knobs_rt");
    plan->knobs_comp = inc_opt("knobs_comp");
    plan->ck_cls = inc_opt("ck_cls");

    PyObject* orig_eh = borrow_req("orig_enter_hook");
    if (orig_eh) { Py_INCREF(orig_eh); plan->orig_enter_hook = orig_eh; }
    PyObject* orig_xh = borrow_req("orig_exit_hook");
    if (orig_xh) { Py_INCREF(orig_xh); plan->orig_exit_hook = orig_xh; }
    PyObject* ec = borrow_req("enter_calls");
    if (ec && PyList_CheckExact(ec)) { Py_INCREF(ec); plan->enter_calls = ec; }
    PyObject* xc = borrow_req("exit_calls");
    if (xc && PyList_CheckExact(xc)) { Py_INCREF(xc); plan->exit_calls = xc; }

    PyObject* ug_list = borrow_req("used_globals");
    if (ug_list && PyList_Check(ug_list)) {
        Py_ssize_t n_ug = PyList_GET_SIZE(ug_list);
        for (Py_ssize_t i = 0; i < n_ug; ++i) {
            PyObject* item = PyList_GET_ITEM(ug_list, i);
            if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 3) {
                delete plan;
                Py_RETURN_FALSE;
            }
            GlobalGuard gg;
            gg.dict_obj = PyTuple_GET_ITEM(item, 0);
            gg.key_obj = PyTuple_GET_ITEM(item, 1);
            gg.expected_val = PyTuple_GET_ITEM(item, 2);
            if (!PyDict_CheckExact(gg.dict_obj)) {
                delete plan;
                Py_RETURN_FALSE;
            }
            Py_INCREF(gg.dict_obj);
            Py_INCREF(gg.key_obj);
            Py_INCREF(gg.expected_val);
            plan->used_globals.push_back(gg);
        }
    }

    Py_INCREF(guard_id_box);
    plan->guard_id_box = guard_id_box;
    Py_INCREF(force_box);
    plan->force_box = force_box;

    // Parse tensor rules: (pos, strict_contig_bool, align_mode_int)
    Py_ssize_t n_tr = PySequence_Size(tensor_rules_py);
    bool dev_set = false;
    for (Py_ssize_t i = 0; i < n_tr; ++i) {
        PyObject* tr_item = PySequence_GetItem(tensor_rules_py, i);
        int pos = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(tr_item, 0)));
        bool strict_c = PyObject_IsTrue(PyTuple_GET_ITEM(tr_item, 1)) == 1;
        int align_m = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(tr_item, 2)));
        Py_DECREF(tr_item);

        PyObject* sample_t = PyTuple_GET_ITEM(sample_args, pos);
        if (!THPVariable_CheckExact(sample_t)) {
            delete plan;
            Py_RETURN_FALSE;
        }
        const at::Tensor& t = THPVariable_Unpack(sample_t);
        if (!dev_set) {
            plan->exp_dev = t.device();
            dev_set = true;
        }
        TensorRule r;
        r.pos = pos;
        r.ndim = static_cast<int>(t.dim());
        r.dtype = t.scalar_type();
        r.device = t.device();
        r.strict_contig = strict_c;
        r.align_mode = align_m;
        for (int d = 0; d < r.ndim; ++d) {
            r.shape.push_back(t.sizes()[d]);
            r.strides.push_back(t.strides()[d]);
        }
        plan->tensor_rules.push_back(std::move(r));
    }
    if (!dev_set) {
        delete plan;
        Py_RETURN_FALSE;
    }

    // Parse scalar rules from sample_args at scalar positions
    Py_ssize_t n_sr = PySequence_Size(scalar_rules_py);
    for (Py_ssize_t i = 0; i < n_sr; ++i) {
        PyObject* pos_obj = PySequence_GetItem(scalar_rules_py, i);
        int pos = static_cast<int>(PyLong_AsLong(pos_obj));
        Py_DECREF(pos_obj);

        PyObject* sc = PyTuple_GET_ITEM(sample_args, pos);
        ScalarRule sr;
        sr.pos = pos;
        sr.py_type = Py_TYPE(sc);
        Py_INCREF(reinterpret_cast<PyObject*>(sr.py_type));

        if (sc == Py_None || PyBool_Check(sc)) {
            sr.kind = SCALAR_EXACT_OBJ;
            Py_INCREF(sc);
            sr.expected_obj = sc;
        } else if (PyLong_CheckExact(sc)) {
            int ovf = 0;
            long long iv = PyLong_AsLongLongAndOverflow(sc, &ovf);
            if (ovf != 0) {
                if (PyErr_Occurred()) PyErr_Clear();
                Py_DECREF(reinterpret_cast<PyObject*>(sr.py_type));
                delete plan;
                Py_RETURN_FALSE;
            }
            sr.kind = SCALAR_INT64;
            sr.int_val = iv;
        } else if (PyFloat_CheckExact(sc)) {
            double dv = PyFloat_AS_DOUBLE(sc);
            if (dv != dv) {
                Py_DECREF(reinterpret_cast<PyObject*>(sr.py_type));
                delete plan;
                Py_RETURN_FALSE;
            }
            sr.kind = SCALAR_FLOAT_BITS;
            std::memcpy(&sr.float_bits, &dv, sizeof(uint64_t));
        } else if (PyUnicode_CheckExact(sc) || PyBytes_CheckExact(sc)) {
            sr.kind = SCALAR_RICHEQ;
            Py_INCREF(sc);
            sr.expected_obj = sc;
        } else {
            Py_DECREF(reinterpret_cast<PyObject*>(sr.py_type));
            delete plan;
            Py_RETURN_FALSE;
        }
        plan->scalar_rules.push_back(sr);
    }

    // Parse overlaps: (w_pos, r_pos, w_bytes, r_bytes)
    Py_ssize_t n_ov = PySequence_Size(overlaps_py);
    for (Py_ssize_t i = 0; i < n_ov; ++i) {
        PyObject* ov_item = PySequence_GetItem(overlaps_py, i);
        OverlapPair ov;
        ov.w_pos = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(ov_item, 0)));
        ov.r_pos = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(ov_item, 1)));
        ov.w_bytes = static_cast<uint64_t>(PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ov_item, 2)));
        ov.r_bytes = static_cast<uint64_t>(PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ov_item, 3)));
        Py_DECREF(ov_item);
        plan->overlaps.push_back(ov);
    }

    // Tracking setup
    Py_ssize_t n_tp = PySequence_Size(track_pos_py);
    if (n_tp > 0 && !plan->tensor_rules.empty()) {
        plan->has_tracking = true;
        plan->prev_tensor_objs.resize(plan->tensor_rules.size(), nullptr);
        for (size_t i = 0; i < plan->tensor_rules.size(); ++i) {
            plan->prev_tensor_objs[i] = PyTuple_GET_ITEM(sample_args, plan->tensor_rules[i].pos);
        }
        bool w_ok = true;
        for (Py_ssize_t j = 0; j < n_tp; ++j) {
            PyObject* p_item = PySequence_GetItem(track_pos_py, j);
            int tpos = static_cast<int>(PyLong_AsLong(p_item));
            Py_DECREF(p_item);
            plan->track_positions.push_back(tpos);
            PyObject* wr = PyWeakref_NewRef(PyTuple_GET_ITEM(sample_args, tpos), nullptr);
            if (wr == nullptr) {
                PyErr_Clear();
                w_ok = false;
            }
            plan->track_wrefs.push_back(wr);
        }
        plan->has_prev_ids = w_ok;
    }

    // C launch callable & pre-allocated call_tuple
    Py_INCREF(c_launch_callable);
    plan->c_launch_callable = c_launch_callable;
    if (PyCFunction_Check(c_launch_callable) && (PyCFunction_GET_FLAGS(c_launch_callable) == METH_VARARGS)) {
        plan->direct_cfunc = PyCFunction_GET_FUNCTION(c_launch_callable);
        plan->direct_cfunc_self = PyCFunction_GET_SELF(c_launch_callable);
    }

    plan->stream_slot = static_cast<int>(PyLong_AsLong(borrow_req("stream_slot")));
    plan->return_pos = static_cast<int>(PyLong_AsLong(borrow_req("return_pos")));
    plan->sel_cand = inc_opt("selected_candidate");

    Py_ssize_t ct_len = PyList_GET_SIZE(call_template_py);
    plan->call_tuple = PyTuple_New(ct_len);
    if (plan->call_tuple == nullptr) {
        delete plan;
        return nullptr;
    }
    PyObject* dyn_marker = borrow_req("dyn_marker");
    for (Py_ssize_t i = 0; i < ct_len; ++i) {
        PyObject* el = PyList_GET_ITEM(call_template_py, i);
        if (dyn_marker != nullptr && PyTuple_Check(el) && PyTuple_GET_SIZE(el) == 2 && PyTuple_GET_ITEM(el, 0) == dyn_marker) {
            int pub_pos = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(el, 1)));
            plan->dynamic_slots.emplace_back(pub_pos, static_cast<int>(i));
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(plan->call_tuple, i, Py_None);
        } else {
            Py_INCREF(el);
            PyTuple_SET_ITEM(plan->call_tuple, i, el);
        }
    }

    plan->next = extras->plans_head;
    extras->plans_head = plan;
    extras->plan_count++;
    Py_RETURN_TRUE;
}

static PyMethodDef kMethods[] = {
    {"init_handle_type", py_init_handle_type, METH_O, "Initialize TritonFastHandle subclass."},
    {"bind_expected_launch", py_bind_expected_launch, METH_VARARGS, "Bind expected handle._launch callable."},
    {"register_plan", py_register_plan, METH_VARARGS, "Register a monomorphic C launch plan."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_nt_triton_fast_ext",
    nullptr,
    -1,
    kMethods
};

}  // namespace

PyMODINIT_FUNC PyInit__nt_triton_fast_ext(void) {
    g_str_launch = PyUnicode_InternFromString("_launch");
    g_str_debug = PyUnicode_InternFromString("debug");
    g_str_pre_run_hooks = PyUnicode_InternFromString("pre_run_hooks");
    g_str_launch_enter_hook = PyUnicode_InternFromString("launch_enter_hook");
    g_str_launch_exit_hook = PyUnicode_InternFromString("launch_exit_hook");
    g_str_instrumentation_mode = PyUnicode_InternFromString("instrumentation_mode");
    g_str_selected_tuning_candidate = PyUnicode_InternFromString("_selected_tuning_candidate");
    if (!g_str_launch || !g_str_debug || !g_str_pre_run_hooks ||
        !g_str_launch_enter_hook || !g_str_launch_exit_hook ||
        !g_str_instrumentation_mode || !g_str_selected_tuning_candidate) {
        return nullptr;
    }
    return PyModule_Create(&kModuleDef);
}
'''

_EXT_STATE: dict[str, object] = {
    "loaded": False,
    "mod": None,
    "handle_cls": None,
    "base_cls": None,
}
_DYN_ARG_MARKER = object()


def _detect_torch_backend_define(torch_mod, include_dirs: list[str]) -> str:
    macros_text = ""
    for inc in include_dirs:
        p = Path(inc) / "torch" / "headeronly" / "macros" / "Macros.h"
        if p.exists():
            try:
                macros_text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                pass
            break
    ver = str(getattr(torch_mod, "__version__", "")).lower()
    if "USE_HPCC" in macros_text and (
        "mars" in ver or "hpcc" in ver or Path("/opt/hpcc").exists()
    ):
        return "-DUSE_HPCC=1"
    if getattr(getattr(torch_mod, "version", None), "hip", None) and (
        "USE_ROCM" in macros_text or "rocm" in ver
    ):
        return "-DUSE_ROCM=1"
    return "-DUSE_CUDA=1"


def _load_ext_module():
    if _EXT_STATE["loaded"]:
        return _EXT_STATE["mod"]
    _EXT_STATE["loaded"] = True

    if os.name == "nt" or os.environ.get("NINETOOTHED_DISABLE_C_FAST_LAUNCH") == "1":
        return None

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        return None

    try:
        import torch

        py_inc = sysconfig.get_path("include")
        if not py_inc or not Path(py_inc).exists():
            return None

        torch_dir = Path(torch.__file__).resolve().parent
        inc_dirs = [
            str(p)
            for p in (
                torch_dir / "include",
                torch_dir / "include" / "torch" / "csrc" / "api" / "include",
            )
            if p.exists()
        ]
        lib_dirs = [str(p) for p in (torch_dir / "lib",) if p.exists()]
        if not inc_dirs or not lib_dirs:
            return None

        backend_def = _detect_torch_backend_define(torch, inc_dirs)
        digest = hashlib.sha256(
            (
                f"{_EXT_SCHEMA_VERSION}|{sys.version_info.major}.{sys.version_info.minor}|"
                f"{torch.__version__}|{backend_def}|{_CPP_SOURCE}"
            ).encode("utf-8")
        ).hexdigest()[:20]

        ext_dir = CACHE_DIR / "c_ext"
        ext_dir.mkdir(parents=True, exist_ok=True)
        so_path = ext_dir / f"_nt_triton_fast_ext_{digest}.so"

        if not so_path.exists():
            with cache_lock(TOOLCHAIN_LOCK_DIR / f"triton_fast_ext_{digest}"):
                if not so_path.exists():
                    cpp_path = ext_dir / f"_nt_triton_fast_ext_{digest}_{os.getpid()}.cpp"
                    tmp_so = ext_dir / f"_nt_triton_fast_ext_{digest}_{os.getpid()}.so"
                    try:
                        cpp_path.write_text(_CPP_SOURCE, encoding="utf-8")
                        cmd = [
                            cxx,
                            "-O3",
                            "-shared",
                            "-fPIC",
                            "-std=c++17",
                            backend_def,
                            f"-I{py_inc}",
                            *[f"-I{p}" for p in inc_dirs],
                            str(cpp_path),
                            f"-L{lib_dirs[0]}",
                            f"-Wl,-rpath,{lib_dirs[0]}",
                            "-ltorch_python",
                            "-ltorch_cpu",
                            "-lc10",
                            "-o",
                            str(tmp_so),
                        ]
                        proc = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=45,
                            check=False,
                        )
                        if proc.returncode != 0 or not tmp_so.exists():
                            return None
                        os.replace(tmp_so, so_path)
                    finally:
                        cpp_path.unlink(missing_ok=True)
                        tmp_so.unlink(missing_ok=True)

        spec = importlib.util.spec_from_file_location("_nt_triton_fast_ext", str(so_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT_STATE["mod"] = mod
        return mod
    except Exception:  # noqa: BLE001
        return None


def get_triton_handle_class(base_handle_cls):
    mod = _load_ext_module()
    if mod is None:
        return base_handle_cls
    cached = _EXT_STATE["handle_cls"]
    if cached is not None and _EXT_STATE.get("base_cls") is base_handle_cls:
        return cached
    try:
        fast_cls = mod.init_handle_type(base_handle_cls)
        _EXT_STATE["handle_cls"] = fast_cls
        _EXT_STATE["base_cls"] = base_handle_cls
        return fast_cls
    except Exception:  # noqa: BLE001
        return base_handle_cls


def bind_fast_handle_launch(handle, launch_fn) -> None:
    mod = _EXT_STATE["mod"]
    if mod is None:
        return
    try:
        mod.bind_expected_launch(handle, launch_fn)
    except Exception:  # noqa: BLE001
        return


def try_register_c_fast_plan(
    target_handle,
    *,
    plan_tag,
    fast_spec: dict,
    ck_spec: dict,
    contig_bytes,
    sample_args: tuple,
    guard_id_box: list,
    force_box: list,
    is_strict_contiguous_fn,
    selected_candidate=None,
) -> bool:
    mod = _EXT_STATE["mod"]
    if mod is None or target_handle is None or fast_spec is None or ck_spec is None:
        return False

    try:
        import torch

        n_public = fast_spec["n_public"]
        if len(sample_args) != n_public:
            return False

        tensor_rules = fast_spec["tensor_rules"]
        scalar_positions = fast_spec["scalar_positions"]
        writer_positions = fast_spec["writer_positions"]
        reader_positions = fast_spec["reader_positions"]
        span_pos_index = fast_spec["span_pos_index"]
        track_positions = fast_spec["track_positions"]
        has_outputs = fast_spec["has_outputs"]
        first_output_pos = fast_spec["first_output_pos"]

        has_alias_check = bool(writer_positions and reader_positions)
        if has_alias_check and contig_bytes is None:
            return False

        tensor_pos_set = {r[0] for r in tensor_rules}
        scalar_pos_set = set(scalar_positions)

        is_v33 = bool(ck_spec["is_v33"])
        exp_dev = int(ck_spec["exp_dev"])
        plan_descriptors = ck_spec["plan_descriptors"]
        non_constexpr_indices = ck_spec["non_constexpr_indices"]
        grid_0, grid_1, grid_2 = ck_spec["grid"]
        base_ns = ck_spec["base_ns"]

        kernel_tensor_align: dict[int, bool] = {}
        call_items = []
        for kind, payload, is_tensor, is_aligned16 in plan_descriptors:
            if kind == "literal":
                call_items.append(payload)
            elif kind == "positional":
                pos = int(payload)
                if not (0 <= pos < n_public):
                    return False
                call_items.append((_DYN_ARG_MARKER, pos))
                if is_tensor:
                    if pos not in tensor_pos_set:
                        return False
                    prev = kernel_tensor_align.get(pos)
                    if prev is not None and prev != bool(is_aligned16):
                        return False
                    kernel_tensor_align[pos] = bool(is_aligned16)
                else:
                    if pos not in scalar_pos_set:
                        return False
            else:
                return False

        for pos in scalar_positions:
            sc = sample_args[pos]
            if type(sc) is complex:
                return False
            if type(sc) is float and sc != sc:
                return False
            if type(sc) is int:
                # Ensure fits signed int64
                struct.pack("=q", sc)

        c_tensor_rules = []
        for pos, _ndim, _sdims, _edt in tensor_rules:
            sample_t = sample_args[pos]
            if type(sample_t) is not torch.Tensor:
                return False
            s_dev = sample_t.device
            if s_dev.type != "cuda" or s_dev.index != exp_dev:
                return False
            sh_t = tuple(sample_t.shape)
            st_t = tuple(sample_t.stride())
            strict_c = bool(len(sh_t) > 0 and is_strict_contiguous_fn(sh_t, st_t))
            if pos in kernel_tensor_align:
                align_m = 1 if kernel_tensor_align[pos] else -1
            else:
                align_m = 0
            c_tensor_rules.append((pos, strict_c, align_m))

        c_overlaps = []
        if has_alias_check:
            for w_idx in writer_positions:
                w_b = int(contig_bytes[span_pos_index[w_idx]])
                for r_idx in reader_positions:
                    r_b = int(contig_bytes[span_pos_index[r_idx]])
                    c_overlaps.append((w_idx, r_idx, w_b, r_b))

        run_items = (
            call_items
            if is_v33
            else [call_items[idx] for idx in non_constexpr_indices]
        )

        ck_run = base_ns["_ck_run"]
        ck_func = base_ns["_ck_func"]
        ck_packed = base_ns["_ck_packed"]
        raw_launch = getattr(ck_run, "launch", None)
        if (
            raw_launch is not None
            and callable(raw_launch)
            and getattr(ck_run, "global_scratch_size", -1) == 0
            and getattr(ck_run, "profile_scratch_size", -1) == 0
        ):
            c_launch_callable = raw_launch
            call_template = [
                grid_0,
                grid_1,
                grid_2,
                0,  # stream_slot = 3
                ck_func,
                None,
                None,
                ck_packed,
                None,
                None,
                None,
                *run_items,
            ]
        else:
            c_launch_callable = ck_run
            call_template = [
                grid_0,
                grid_1,
                grid_2,
                0,  # stream_slot = 3
                ck_func,
                ck_packed,
                None,
                None,
                None,
                *run_items,
            ]

        triton_kernel = base_ns["_kernel"]
        used_globals_raw = getattr(triton_kernel, "used_global_vals", None) or {}
        c_used_globals = []
        for (g_name, _), (g_val, g_dict) in used_globals_raw.items():
            if not isinstance(g_dict, dict):
                return False
            c_used_globals.append((g_dict, g_name, g_val))

        align_sig = tuple(sorted(kernel_tensor_align.items()))
        full_tag = (id(triton_kernel), plan_tag, align_sig)

        spec_payload = {
            "plan_tag": full_tag,
            "sample_args": tuple(sample_args),
            "tensor_rules": c_tensor_rules,
            "scalar_rules": tuple(scalar_positions),
            "overlaps": c_overlaps,
            "track_positions": tuple(track_positions),
            "guard_id_box": guard_id_box,
            "force_box": force_box,
            "c_launch_callable": c_launch_callable,
            "call_template": call_template,
            "dyn_marker": _DYN_ARG_MARKER,
            "stream_slot": 3,
            "return_pos": int(first_output_pos) if has_outputs else -1,
            "selected_candidate": selected_candidate,
            "get_stream_fn": base_ns["_get_stream"],
            "triton_kernel": triton_kernel,
            "is_v33": is_v33,
            "exp_dev": exp_dev,
            "knobs_rt": base_ns.get("_knobs_rt"),
            "knobs_comp": base_ns.get("_knobs_comp"),
            "ck_cls": base_ns.get("_ck_cls"),
            "orig_enter_hook": base_ns.get("_orig_enter_hook"),
            "orig_exit_hook": base_ns.get("_orig_exit_hook"),
            "enter_calls": base_ns.get("_enter_calls"),
            "exit_calls": base_ns.get("_exit_calls"),
            "used_globals": c_used_globals,
        }
        return bool(mod.register_plan(target_handle, spec_payload))
    except Exception:  # noqa: BLE001
        return False
