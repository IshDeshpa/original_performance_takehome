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
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    DebugInfo,
    Engine,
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
            if name in self.scratch:
                return self.scratch[name]
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        #print(f"ALLOC({name}[{length}]@{addr})")
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def scratch_const_bcast(self, vals: list[tuple[str, int]], names: list[str | None] | None = None):
        # pad names to length of vals
        pad_names: list[str | None] = [None]*len(vals)
        if names: 
            pad_names[0:min(len(names), len(vals))] = names[0:len(names)]
        names = pad_names

        # broadcast const with instruction packing
        load = []
        valu = []
        addrs = {}

        # NOTE: be careful, this bcast won't work if the singular const is already initialized
        for i, (const_type,val) in enumerate(vals):
            if names[i] not in addrs:
                if const_type == "addr":
                    bcast_addr = val
                    #print(f"CONST_ADDR({names[i]}[{VLEN}]@{bcast_addr})")
                elif const_type == "val":
                    bcast_addr = self.alloc_scratch(names[i], 8)
                    load.append(("const", bcast_addr, val)) # put the value in scratch
                    #print(f"CONST_VAL({names[i]}[{VLEN}]@{bcast_addr} = {val})")
                else:
                    raise ValueError(const_type + " is not valid")

                valu.append(("vbroadcast", bcast_addr, bcast_addr))

                addrs[names[i]] = bcast_addr
                self.const_map[val] = bcast_addr
            else:
                print(str(names[i]) + " found in addrs")

        if len(load) > 0 or len(valu) > 0:
            for ind in range(0, len(load) + SLOT_LIMITS["load"], SLOT_LIMITS["load"]):
                self.add("load", load[ind:ind+SLOT_LIMITS["load"]])

            for ind in range(0, len(valu) + SLOT_LIMITS["valu"], SLOT_LIMITS["valu"]):
                self.add("valu", valu[ind:ind+SLOT_LIMITS["valu"]])

        return addrs

    def build_hash(self, val_hash_addr, tmp1_vec, tmp2_vec, round, batch_ofs, h_val_consts):
        for hi, (op1, _, op2, op3, _) in enumerate(HASH_STAGES):
            self.add("valu", (op1, tmp1_vec, val_hash_addr, h_val_consts[hi * 2]))
            self.add("valu", (op3, tmp2_vec, val_hash_addr, h_val_consts[hi * 2 + 1]))

            self.add("valu", (op2, val_hash_addr, tmp1_vec, tmp2_vec))

            self.add("debug", ("vcompare", val_hash_addr, tuple((round, batch_ofs+i, "hash_stage", hi) for i in range(VLEN))))

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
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

        init_vars_single = []
        init_vars_bcast = []

        for (i, v) in enumerate(init_vars):
            if v in ["n_nodes", "inp_indices_p", "inp_values_p", "forest_values_p"]:
                init_vars_bcast.append((i, v))
            else:
                init_vars_single.append((i, v))

        # allocate all the scratch var names
        for (i,v) in init_vars_single:
            self.alloc_scratch(v, 1)

        for (i,v) in init_vars_bcast:
            self.alloc_scratch(v, 8)

        tmp = self.alloc_scratch("tmp")

        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp, i))
            self.add("load", ("load", self.scratch[v], tmp))

        consts = [
            ("val", 0), 
            ("val", 1), 
            ("val", 2), 
            # ("addr", self.scratch["inp_indices_p"]),
            # ("addr", self.scratch["inp_values_p"]),
            ("addr", self.scratch["forest_values_p"]),
            ("addr", self.scratch["n_nodes"]),
        ]

        names: list[str | None] = [
            "zero_vec",
            "one_vec",
            "two_vec",
            # "start_idx_addr_vec",
            # "start_val_addr_vec",
            "tree_addr_vec",
            "n_vec"
        ]

        for hi, (_, val1, _, _, val3) in enumerate(HASH_STAGES):
            consts.append(("val", val1))
            names.append("val1_" + str(hi) + "_vec")

            consts.append(("val", val3))
            names.append("val3_" + str(hi) + "_vec")

        # pprint.pp(consts)
        # pprint.pp(names)

        bconsts = self.scratch_const_bcast(
            consts, names
        )

        # pprint.pp(bconsts)

        zero_vec = bconsts["zero_vec"]
        one_vec = bconsts["one_vec"]
        two_vec = bconsts["two_vec"]
        # start_idx_addr_vec = bconsts["start_idx_addr_vec"]
        # start_val_addr_vec = bconsts["start_val_addr_vec"]
        tree_addr_vec = bconsts["tree_addr_vec"]
        n_vec = bconsts["n_vec"]

        start_idx_addr = self.scratch["inp_indices_p"]
        start_val_addr = self.scratch["inp_values_p"]

        h_val_consts = []
        for hi, (_, val1, _, _, val3) in enumerate(HASH_STAGES):
            h_val_consts.append(bconsts["val1_" + str(hi) + "_vec"])
            h_val_consts.append(bconsts["val3_" + str(hi) + "_vec"])

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting loop"))

        idx_addr = self.alloc_scratch("idx_addr")
        val_addr = self.alloc_scratch("val_addr")

        for round in range(rounds):
            self.add("alu", [
                ("+", idx_addr, start_idx_addr, zero_vec),
                ("+", val_addr, start_val_addr, zero_vec),
            ])

            for batch_ofs in range(0, batch_size, VLEN):
                idx = self.alloc_scratch("idx", VLEN)
                val = self.alloc_scratch("val", VLEN)

                # loads VLEN consec. addresses
                self.add("load", [
                    ("vload", idx, idx_addr),
                    ("vload", val, val_addr)
                ])

                self.add("debug", ("vcompare", idx, tuple((round, batch_ofs+i, "idx") for i in range(VLEN))))
                self.add("debug", ("vcompare", val, tuple((round, batch_ofs+i, "val") for i in range(VLEN))))

                node_addr = self.alloc_scratch("node_addr", VLEN)
                two_idx = self.alloc_scratch("two_idx", VLEN)
                n_limit = self.alloc_scratch("n_limit", VLEN)

                self.add("valu", [
                    ("+", node_addr, tree_addr_vec, idx),
                    ("*", two_idx, idx, two_vec),
                    ("-", n_limit, n_vec, two_vec)
                ])
                
                node_val = self.alloc_scratch("node_val", VLEN)

                for k in range(0, 8, 2):
                    self.add("load", [
                        ("load_offset", node_val, node_addr, k),
                        ("load_offset", node_val, node_addr, k+1)
                    ])

                self.add("debug", ("vcompare", node_val, tuple((round, batch_ofs+i, "node_val") for i in range(VLEN))))
                
                cond = self.alloc_scratch("cond", VLEN)
                self.add("valu", [
                    ("^", val, val, node_val),
                    ("<", cond, n_limit, two_idx)  # if 1, children are invalid and idx should wrap
                ])

                #val_hash_addr = self.alloc_scratch("val_hash_addr", VLEN)
                tmp1_vec = self.alloc_scratch("tmp1_vec", VLEN)
                tmp2_vec = self.alloc_scratch("tmp2_vec", VLEN)
                self.build_hash(val, tmp1_vec, tmp2_vec, round, batch_ofs, h_val_consts)

                self.add("debug", ("vcompare", val, tuple((round, batch_ofs+i, "hashed_val") for i in range(VLEN))))
                
                self.add("valu", [
                    ("+", idx, two_idx, one_vec),
                    ("%", tmp1_vec, val, two_vec),
                ])

                self.add("valu", [
                    ("+", idx, idx, tmp1_vec)
                ])

                self.add("debug", ("vcompare", idx, tuple((round, batch_ofs+i, "next_idx") for i in range(VLEN))))

                # writes 2*idx+(val%2) if cond == 0, else writes 0
                self.add("flow", ("vselect", idx, cond, zero_vec, idx))

                self.add("debug", ("vcompare", idx, tuple((round, batch_ofs+i, "wrapped_idx") for i in range(VLEN))))

                self.add("store", [
                    ("vstore", idx_addr, idx),
                    ("vstore", val_addr, val)
                ])

                # increment
                self.add("flow", [
                    ("add_imm", idx_addr, idx_addr, VLEN),
                ])
                self.add("flow", [
                    ("add_imm", val_addr, val_addr, VLEN)
                ])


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

    print("MEM_LEN: ", len(mem))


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
    
    for i in range(7):
        print(f"mem[{i}]={mem[i]}")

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
