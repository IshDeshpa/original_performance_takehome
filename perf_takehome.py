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
from typing import Literal, Callable

from problem import (
    HASH_STAGES,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    DebugInfo,
    Engine,
    Input,
    Machine,
    Tree,
    build_mem_image,
    reference_kernel,
    reference_kernel2,
)

MINIBATCH_SIZE = VLEN * SLOT_LIMITS["valu"]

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

    def add_packed(self, engine: Engine | Literal["debug"], slot: tuple | list[tuple]):
        for ind in range(0, len(slot), SLOT_LIMITS[engine]):
            self.add(engine, slot[ind:ind+SLOT_LIMITS[engine]])

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            if name in self.scratch:
                return self.scratch[name]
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

    def build_hash(self, vals, tmp1_vec, tmp2_vec, ofs, h_val_consts, minibatch_size, batch_size):
        for hi, (op1, _, op2, op3, _) in enumerate(HASH_STAGES):
            self.add_foreach(
                ["valu", "valu", "debug"],
                lambda i, i_b, i_mb, round: [
                    [
                        slot
                        for slot in [
                            (op1, tmp1_vec + i, vals + i_b, h_val_consts[hi * 2]),
                            (op3, tmp2_vec + i, vals + i_b, h_val_consts[hi * 2 + 1]),
                        ]
                    ],
                    [
                        (op2, vals + i_b, tmp1_vec + i, tmp2_vec + i)
                    ],
                    [
                        (
                            "vcompare",
                            vals + i_b,
                            tuple((round, i_b + j, "hash_stage", hi) for j in range(VLEN)),
                        )
                    ]
                ],
                minibatch_size,
                VLEN,
                ofs,
                batch_size,
            )

    def add_foreach(self, engs: list[Engine | Literal["debug"]], slot_func: Callable[[int, int, int, int], list[list[tuple]]], size: int, step: int, ofs: int, batch_size: int):
        instrs_len = len(engs)

        # generate slots
        slots = [[] for _ in range(instrs_len)]
        for i in range(0, size, step):
            i_b = (ofs+i) % batch_size # 0 - 255
            i_mb = i_b%MINIBATCH_SIZE # 0 - 47
            round = (ofs+i)//batch_size

            res = slot_func(i, i_b, i_mb, round)

            assert(len(res) == instrs_len)
            for instr in range(instrs_len):
                slots[instr].extend(res[instr])

        # build!
        for instr in range(instrs_len):
            if slots[instr]:
                self.add_packed(engs[instr], slots[instr])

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

        # allocate all the scratch var names
        for v in init_vars:
            self.alloc_scratch(v, 1)
        _ = self.alloc_scratch(length=1) # padding

        minibatch_const = self.alloc_scratch("minibatch_const", VLEN)
        mem_size_const = self.alloc_scratch("mem_size", VLEN)

        # allocate necessary const vecs
        one_vec = self.alloc_scratch("one_vec", VLEN)
        zero_vec = self.alloc_scratch("zero_vec", VLEN)
        two_vec = self.alloc_scratch("two_vec", VLEN)
        vlen_vec = self.alloc_scratch("vlen_const", VLEN)
        tree_addr_vec = self.alloc_scratch("tree_addr_vec", VLEN)
        n_vec = self.alloc_scratch("n_vec", VLEN)
        start_idx_addr_vec = self.alloc_scratch("start_idx_addr_vec", VLEN)
        start_val_addr_vec = self.alloc_scratch("start_val_addr_vec", VLEN)

        # first load
        init_load = [
            ("vload", 0, 0), # loads all 7 input args
            ("const", one_vec, 1),
            ("const", two_vec, 2),
            ("const", vlen_vec, VLEN),
            ("const", minibatch_const, MINIBATCH_SIZE),
            ("const", mem_size_const, 2566)
        ]

        init_valu = [
            ("vbroadcast", one_vec, one_vec),
            ("vbroadcast", two_vec, two_vec),
            ("vbroadcast", vlen_vec, vlen_vec),
            ("vbroadcast", minibatch_const, minibatch_const),
            ("vbroadcast", mem_size_const, mem_size_const),
            ("vbroadcast", tree_addr_vec, self.scratch["forest_values_p"]),
            ("vbroadcast", n_vec, self.scratch["n_nodes"]),
            ("vbroadcast", start_idx_addr_vec, self.scratch["inp_indices_p"]),
            ("vbroadcast", start_val_addr_vec, self.scratch["inp_values_p"])
        ]

        h_val_consts = []

        for hi, (_, val1, _, _, val3) in enumerate(HASH_STAGES):
            h_val_consts.append(self.alloc_scratch("val1_" + str(hi) + "_vec", VLEN))
            init_load.append(("const", h_val_consts[-1], val1))
            init_valu.append(("vbroadcast", h_val_consts[-1], h_val_consts[-1]))
            h_val_consts.append(self.alloc_scratch("val3_" + str(hi) + "_vec", VLEN))
            init_load.append(("const", h_val_consts[-1], val3))
            init_valu.append(("vbroadcast", h_val_consts[-1], h_val_consts[-1]))

        self.add_packed("load", init_load)
        self.add_packed("valu", init_valu)

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting loop"))

        # set up offsets
        load_offsets = self.alloc_scratch("load_offsets", VLEN*2)
        # load_offsets[0:7] = [0, 8, 16, 24, 32, 40, 48, 56]
        # load_offsets[8:15] = [64, 64, 64, 64, 64, 64, 64, 64]

        # set up load_offsets
        # load_offsets[0] = 0 by default
        self.add("alu", [
            ("+", load_offsets+1, one_vec, zero_vec), # load_offsets[1] = 1
            ("+", load_offsets+2, two_vec, zero_vec), # load_offsets[2] = 1+1
            ("+", load_offsets+3, two_vec, one_vec), # load_offsets[3] = 2+1
            ("+", load_offsets+4, two_vec, two_vec), # load_offsets[4] = 2+2
            ("-", load_offsets+6, vlen_vec, two_vec), # load_offsets[6] = 8 - 2
            ("-", load_offsets+7, vlen_vec, one_vec), # load_offsets[7] = 8 - 1
        ])

        self.add("alu", [
            ("+", load_offsets+5, load_offsets+4, one_vec), # load_offsets[5] = 3+2
        ])

        self.add("valu", [
            ("*", load_offsets, load_offsets, vlen_vec), # multiply by 8 to get it to proper vector offsets
            ("*", load_offsets+8, vlen_vec, vlen_vec)
        ])

        idx_addr = self.alloc_scratch("idx_addr", VLEN)
        val_addr = self.alloc_scratch("val_addr", VLEN)

        self.add("valu", [
            ("+", idx_addr, start_idx_addr_vec, load_offsets),
            ("+", val_addr, start_val_addr_vec, load_offsets),
        ])

        idxs = self.alloc_scratch("idxs", batch_size)
        vals = self.alloc_scratch("vals", batch_size)

        for j in range(0, batch_size, VLEN * VLEN):
            # load 8 values per idx_addr, which there are 8 of
            self.add_packed("load", [
                slot
                for i in range(VLEN)
                for slot in [
                    ("vload", idxs + j + i*VLEN, idx_addr + i),
                    ("vload", vals + j + i*VLEN, val_addr + i),
                ]
            ])

            # add 64 to every idx_addr and val_addr
            self.add_packed("valu", [
                ("+", idx_addr, idx_addr, load_offsets+8),
                ("+", val_addr, val_addr, load_offsets+8),
            ])

        def wrap_cond(round): 
            return round % forest_height == 0 and round > 0 

        for ofs in range(0, batch_size * rounds, MINIBATCH_SIZE):
            mb_clip = min(batch_size * rounds - ofs, MINIBATCH_SIZE)

            foreach_vlen = (mb_clip, VLEN, ofs, batch_size)
            foreach_one = (mb_clip, 1, ofs, batch_size)

            self.add_foreach(["debug", "debug"], 
                lambda i, i_b, i_mb, round: 
                    [
                        [("vcompare", idxs + i_b, tuple((round, i_b+j, "idx") for j in range(VLEN)))],

                        [("vcompare", vals + i_b, tuple((round, i_b+j, "val") for j in range(VLEN)))]
                    ]  if not wrap_cond(round) else [[], []]
            , *foreach_vlen)

            two_idx = self.alloc_scratch("two_idx", MINIBATCH_SIZE)
            node_addr = self.alloc_scratch("node_addr", MINIBATCH_SIZE)

            self.add_foreach(
                ["valu"],
                lambda i, i_b, i_mb, round: [
                    [
                        ("+", node_addr + i, tree_addr_vec, idxs + i_b),
                        ("*", two_idx + i, two_vec, idxs + i_b),
                    ]
                ],
                *foreach_vlen,
            )

            node_val = self.alloc_scratch("node_val", MINIBATCH_SIZE)
            
            self.add_foreach(
                ["load"],
                lambda i, i_b, i_mb, round: [
                    [
                        ("load_offset", node_val, node_addr, i)
                    ]
                ],
                *foreach_one
            )

            cond = self.alloc_scratch("cond", MINIBATCH_SIZE)
            self.add_foreach(
                ["debug", "valu"],
                lambda i, i_b, i_mb, round: [
                    [
                        ("vcompare", node_val+i, tuple((round, i_b+j, "node_val") for j in range(VLEN)))
                    ],
                    [
                        ("^", vals+i_b, vals+i_b, node_val+i)
                    ]
                ], 
                *foreach_vlen
            )

            tmp1_vec = self.alloc_scratch("tmp1_vec", MINIBATCH_SIZE)
            tmp2_vec = self.alloc_scratch("tmp2_vec", MINIBATCH_SIZE)

            self.build_hash(vals, tmp1_vec, tmp2_vec, ofs, h_val_consts, mb_clip, batch_size)

            self.add_foreach(
                ["debug", "valu", "valu", "debug"],
                lambda i, i_b, i_mb, round: [
                    [
                        ("vcompare", vals+i_b, tuple((round, i_b+j, "hashed_val") for j in range(VLEN)))
                    ],
                    [
                        slot
                        for slot in [
                            ("+", idxs+i_b, two_idx+i, one_vec),
                            ("%", tmp1_vec+i, vals+i_b, two_vec),
                            ("-", cond+i, cond+i, one_vec)
                        ]
                    ] if not wrap_cond(round) else [],
                    [
                        ("+", idxs+i_b, idxs+i_b, tmp1_vec+i)
                    ] if not wrap_cond(round) else [],
                    [
                        ("vcompare", idxs+i_b, tuple((round, i_b+j, "next_idx") for j in range(VLEN)))
                    ] if not wrap_cond(round) else []
                ],
                *foreach_vlen
            )

            self.add_foreach(
                ["valu", "debug"],
                lambda i, i_b, i_mb, round: 
                    [
                        [("&", idxs+i_b, idxs+i_b, zero_vec)] if wrap_cond(round) else [],
                        [("vcompare", idxs+i_b, tuple((round, i_b+j, "wrapped_idx") for j in range(VLEN)))]
                    ]
                ,*foreach_vlen
            )

        # Store only once at the end
        self.add("valu", [
            ("+", idx_addr, start_idx_addr_vec, load_offsets),
            ("+", val_addr, start_val_addr_vec, load_offsets),
        ])
        
        for j in range(0, batch_size, VLEN * VLEN):
            # load 8 values per idx_addr, which there are 8 of
            self.add_packed("store", [
                slot
                for i in range(VLEN)
                for slot in [
                    ("vstore", idx_addr + i, idxs + j + i*VLEN),
                    ("vstore", val_addr + i, vals + j + i*VLEN),
                ]
            ])

            # add 64 to every idx_addr and val_addr
            self.add_packed("valu", [
                ("+", idx_addr, idx_addr, load_offsets+8),
                ("+", val_addr, val_addr, load_offsets+8),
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
