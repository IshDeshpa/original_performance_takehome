"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

# from collections import defaultdict
import random
import unittest
import pprint
from enum import Enum
from typing import Any, Literal

from problem import (
    HASH_STAGES,
    SLOT_LIMITS,
    # VLEN,
    N_CORES,
    SCRATCH_SIZE,
    DebugInfo,
    Engine,
    Location,
    Instruction,
    Input,
    Machine,
    Tree,
    build_mem_image,
    reference_kernel,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine | Literal["debug"], tuple | list[tuple]]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            if isinstance(slot, list):
                assert(len(slot) <= SLOT_LIMITS[engine])
                instrs.append({engine: slot})
            else:
                instrs.append({engine: [slot]})

        return instrs

    def add(self, engine: Engine | Literal["debug"], slot: tuple | list[tuple]):
        if isinstance(slot, list):
            assert(len(slot) <= SLOT_LIMITS[engine])
            self.instrs.append({engine: slot})
        else:
            self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", [
                (op1, tmp1, val_hash_addr, self.scratch_const(val1)),
                (op3, tmp2, val_hash_addr, self.scratch_const(val3))
            ]))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")
        tmp4 = self.alloc_scratch("tmp4")

        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]

        # allocate all the scratch var names
        for v in init_vars:
            self.alloc_scratch(v, 1)

        # load mem values (initialized in build_mem_image) into scratch
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i)) # scratch[tmp1] <- i
            self.add("load", ("load", self.scratch[v], tmp1)) # scratch[rounds] <- mem[scratch[tmp1]]

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        # Pause instructions are matched up with yield statements in the reference
        # kernel to let you debug at intermediate steps. The testing harness in this
        # file requires these match up to the reference kernel's yields, but the
        # submission harness ignores them.
        self.add("flow", ("pause",))
        # Any debug engine instruction is ignored by the submission simulator
        self.add("debug", ("comment", "Starting loop"))

        body = []  # array of slots

        # Scalar scratch registers
        tmp_idx = self.alloc_scratch("tmp_idx")
        tmp_node_val = self.alloc_scratch("tmp_node_val")

        tmp_val = self.alloc_scratch("tmp_val")

        tmp_addr = self.alloc_scratch("tmp_addr")
        tmp_addr2 = self.alloc_scratch("tmp_addr2")

        for round in range(rounds):
            for i in range(batch_size):
                i_const = self.scratch_const(i)

                # idx = mem[inp_indices_p + i] || val = mem[inp_values_p + i]
                body.append(("alu", [
                    ("+", tmp_addr, self.scratch["inp_indices_p"], i_const), 
                    ("+", tmp_addr2, self.scratch["inp_values_p"], i_const)
                ]))
                body.append(("load", [
                    ("load", tmp_idx, tmp_addr), 
                    ("load", tmp_val, tmp_addr2)
                ]))

                body.append(("debug", ("compare", tmp_idx, (round, i, "idx"))))
                body.append(("debug", ("compare", tmp_val, (round, i, "val"))))

                # tmp_addr := forest_values_p + tmp_idx || tmp3 := tmp_idx * 2 || tmp4 := n_nodes - 2 || tmp_idx = 0
                body.append(("alu", [
                    ("+", tmp_addr, self.scratch["forest_values_p"], tmp_idx), 
                    ("*", tmp3, tmp_idx, two_const),
                    ("-", tmp4, self.scratch["n_nodes"], two_const),
                    ("&", tmp_idx, zero_const, zero_const)
                ]))

                # tmp_node_val := mem[tmp_addr]
                body.append(("load", ("load", tmp_node_val, tmp_addr)))
                body.append(("debug", ("compare", tmp_node_val, (round, i, "node_val"))))

                # tmp_val := myhash(tmp_val ^ node_val) || tmp4 := tmp4 < tmp3 (n_nodes - 2 < idx * 2)
                body.append(("alu", [
                    ("^", tmp_val, tmp_val, tmp_node_val), 
                    ("<", tmp4, tmp4, tmp3)
                ]))
                body.extend(self.build_hash(tmp_val, tmp1, tmp2, round, i))
                body.append(("debug", ("compare", tmp_val, (round, i, "hashed_val"))))

                # jump over skip section if tmp1 != 0
                body.append(("flow", ("cond_jump_rel", tmp4, 3)))

                ### SKIP SECTION
                # tmp1 := tmp_val % 2 || tmp_idx := tmp3 + 1
                body.append(("alu", [("%", tmp1, tmp_val, two_const), ("+", tmp_idx, tmp3, one_const)]))
                # tmp_idx := tmp1 + tmp_idx
                body.append(("alu", ("+", tmp_idx, tmp1, tmp_idx)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "next_idx"))))
                ### END SKIP SECTION

                body.append(("debug", ("compare", tmp_idx, (round, i, "wrapped_idx"))))
                # mem[inp_values_p + i] = val || mem[inp_indices_p + i] = idx
                body.append(("alu", [("+", tmp_addr, self.scratch["inp_values_p"], i_const), ("+", tmp_addr2, self.scratch["inp_indices_p"], i_const)]))
                body.append(("store", [("store", tmp_addr, tmp_val), ("store", tmp_addr2, tmp_idx)]))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        # Required to match with the yield in reference_kernel2
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    # NOTE: this is how instructions with multiple slots would look
    # instrs : list[Instruction] = [
    #     {"load": # Engine
    #         [('const', 0, 0), ('load', 3, 0)] # Slots
    #     }
    # ]

    value_trace = {}
    machine = Machine(
        mem,
        # instrs,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

def main():
    unittest.main()

if __name__ == "__main__":
    main()
