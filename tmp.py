from problem import HASH_STAGES, SLOT_LIMITS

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
        if val not in self.const_map:
            if const_type == "addr":
                bcast_addr = val
            elif const_type == "val":
                bcast_addr = self.alloc_scratch(names[i], 8)
                load.append(("const", bcast_addr, val)) # put the value in scratch
            else:
                raise ValueError(const_type + " is not valid")

            valu.append(("vbroadcast", bcast_addr, bcast_addr))

            addrs[val] = bcast_addr
            self.const_map[val] = bcast_addr

    if len(load) > 0 or len(valu) > 0:
        for ind in range(0, len(load) + SLOT_LIMITS["load"], SLOT_LIMITS["load"]):
            self.add("load", load[ind:ind+SLOT_LIMITS["load"]])

        for ind in range(0, len(valu) + SLOT_LIMITS["valu"], SLOT_LIMITS["valu"]):
            self.add("valu", valu[ind:ind+SLOT_LIMITS["valu"]])
 
    return addrs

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

def build_hash(self, val_hash_addr, tmp1_vec, tmp2_vec, round, batch_ofs, h_val_consts):
    for hi, (op1, _, op2, op3, _) in enumerate(HASH_STAGES):
        self.add("valu", (op1, tmp1_vec, val_hash_addr, h_val_consts[hi * 2]))
        self.add("valu", (op3, tmp2_vec, val_hash_addr, h_val_consts[hi * 2 + 1]))

        self.add("valu", (op2, val_hash_addr, tmp1_vec, tmp2_vec))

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
        ("addr", self.scratch["inp_indices_p"]),
        ("addr", self.scratch["inp_values_p"]),
        ("addr", self.scratch["forest_values_p"]),
        ("addr", self.scratch["n_nodes"]),
    ]

    names = [
        "zero_vec",
        "one_vec",
        "two_vec",
        "start_idx_addr_vec",
        "start_val_addr_vec",
        "tree_addr_vec",
        "n_vec"
    ]

    for hi, (_, val1, _, _, val3) in enumerate(HASH_STAGES):
        consts.append(("val", val1))
        names.append("val1_" + str(hi) + "_vec")
        consts.append(("val", val3))
        names.append("val3_" + str(hi) + "_vec")

    bconsts = self.scratch_const_bcast(
        consts, names
    )

    zero_vec = bconsts["zero_vec"]
    one_vec = bconsts["one_vec"]
    two_vec = bconsts["two_vec"]
    start_idx_addr_vec = bconsts["start_idx_addr_vec"]
    start_val_addr_vec = bconsts["start_val_addr_vec"]
    tree_addr_vec = bconsts["tree_addr_vec"]
    n_vec = bconsts["n_vec"]

    h_val_consts = []
    for hi, (_, val1, _, _, val3) in enumerate(HASH_STAGES):
        h_val_consts.append(bconsts["val1_" + str(hi) + "_vec"])
        h_val_consts.append(bconsts["val3_" + str(hi) + "_vec"])

    # [0, 1, 2, 3, 4, 5, 6, 7]
    nat_vec = self.alloc_scratch("nat_vec", 8)
    self.add("load", ("const", tmp, nat_vec)) # put addr of nat_vec in tmp
    for i in range(8):
        self.add("flow", ("add_imm", tmp, zero_vec, i))
        self.add("alu", ("+", tmp, tmp, one_vec))
    
    for round in range(rounds):
        for batch_ofs in range(0, batch_size+8, 8):
            batch_ofs_const = self.scratch_const(batch_ofs)
            ofs_vec = self.alloc_scratch("ofs_vec", 8)

            self.add("valu", ("vbroadcast", ofs_vec, batch_ofs_const))

            self.add("valu", ("+", ofs_vec, ofs_vec, nat_vec))

            idx_addr_vec = self.alloc_scratch("idx_addr_vec", 8)
            val_addr_vec = self.alloc_scratch("val_addr_vec", 8)

            self.add("valu", [
                ("+", idx_addr_vec, start_idx_addr_vec, ofs_vec),
                ("+", val_addr_vec, start_val_addr_vec, ofs_vec)
            ])

            idx = self.alloc_scratch("idx", 8)
            val = self.alloc_scratch("val", 8)
            self.add("load", [
                ("vload", idx, idx_addr_vec),
                ("vload", val, val_addr_vec)
            ])

            node_addr = self.alloc_scratch("node_addr", 8)
            two_idx = self.alloc_scratch("two_idx", 8)
            n_limit = self.alloc_scratch("n_limit", 8)

            self.add("valu", [
                ("+", node_addr, tree_addr_vec, idx_addr_vec),
                ("*", two_idx, idx, two_vec),
                ("-", n_limit, n_vec, two_vec)
            ])
            
            node_val = self.alloc_scratch("node_val", 8)
            self.add("load", [
                ("vload", node_val, node_addr)
            ])
            
            cond = self.alloc_scratch("cond", 8)
            self.add("valu", [
                ("^", val, val, node_val),
                ("<", cond, n_limit, two_idx)
            ])

            val_hash_addr = self.alloc_scratch("val_hash_addr", 8)
            tmp1_vec = self.alloc_scratch("tmp1_vec", 8)
            tmp2_vec = self.alloc_scratch("tmp2_vec", 8)
            self.build_hash(val_hash_addr, tmp1_vec, tmp2_vec, round, batch_ofs, h_val_consts)
            
            self.add("valu", [
                ("+", idx, idx, one_vec),
                ("+", tmp1_vec, val, two_vec),
            ])

            self.add("valu", [
                ("+", idx, idx, tmp1_vec)
            ])

            self.add("flow", ("vselect", idx, cond, two_idx, zero_vec))

            self.add("store", [
                ("vstore", idx_addr_vec, idx),
                ("vstore", idx_addr_vec, idx),
            ])
            



