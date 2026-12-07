//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;

use crate::structure::Map;

/// Mac: the clean-up passes over a finished module (from staged-copy), off
/// unless `emit::Options::shader_clean` asks for them.
pub(crate) mod opt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// Mac: what a value is made from ([`Module::made_of`]), from the least
/// to the most the host would need to work it out.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MadeOf {
    /// Constants alone.
    Constants,
    /// Also the program's user data.
    UserData,
    /// Also dwords of title memory the host can name at the draw: of
    /// constant buffers at constant rows, of root views and heap buffer
    /// views at offsets (and heap indices) made of these.
    ConstantBuffer,
    /// Anything else.
    Other,
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // 6 (ONE) is not emitted: the AMD D3D12 driver treats it as UNE, so
    // `v_cmp_lg` lowers as OLT | OGT instead.
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
    /// Stack allocation in address space 0: element count (`i32 1`).
    Alloca(V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: Map<TypeDef, u32>,
    consts: Vec<(Ty, Const)>,
    const_ids: Map<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: HashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// Structures chosen between by a condition: `(cond, other)` by the
    /// one taken where `cond` holds. [`Module::extract`] chooses the field.
    pub chosen: Map<V, (V, V)>,
    /// Loads whose first four fields may lie on the next page of title
    /// memory: per field, the condition under which it does and the load
    /// (of that one dword, through that page's view) whose first field is
    /// then taken instead. [`Module::extract`] chooses. Mac
    /// (`lower::pages`, macOS port).
    pub tails: Map<V, [Option<(V, V)>; 4]>,
    /// Host-owned immutable SRV handles (page table, view addresses, view
    /// strides, view marks) that no shader write can alias: `Effect::Reads`
    /// calls through these handles are pure for `bitcode::opt` CSE across
    /// blocks and stores.
    pub immutable_handles: crate::structure::Set<V>,
    /// Unfilled SSA phis proven to have no constant incoming arms (so
    /// `maybe_constant` does not treat every loop/join value as a constant).
    pub non_const_phis: crate::structure::Set<V>,
    /// Unfilled SSA phis proven unable to fold to a compile-time f32 denormal
    /// constant (every constant incoming arm is non-denormal and every other
    /// arm is non-constant), safe for hardware DAZ compares/adds.
    pub daz_safe_phis: crate::structure::Set<V>,
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = self.types.len() as u32;
        self.types.push(def.clone());
        self.type_ids.insert(def, t);
        Ty(t)
    }

    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        // The key is built once and only copied on a miss: a hit (the common
        // case) must not clone an aggregate's fields.
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// Whether `v` may be a constant to the host's compiler: a constant, a
    /// phi (unfilled yet, [`Op::Phi`]), or arithmetic of those alone; past
    /// a few hundred values looked at, it may.
    pub fn maybe_constant(&self, v: V) -> bool {
        fn walk(m: &Module, v: V, seen: &mut HashMap<V, bool>) -> bool {
            let V::Inst(i) = v else { return true };
            if let Some(&r) = seen.get(&v) {
                return r;
            }
            if seen.len() > 1024 {
                return true;
            }
            seen.insert(v, true);
            let mut all = |vs: &[V]| vs.iter().all(|&x| walk(m, x, seen));
            let r = match &m.insts[i as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => all(&[*a, *b]),
                Op::Cast(_, a) | Op::Extract(a, _) => all(&[*a]),
                Op::Select(c, t, f) => all(&[*c, *t, *f]),
                // The float math the host's compiler can fold (`dx.op.unary.f32`, ...).
                Op::Call(f, args) => {
                    let name = &m.funcs[*f as usize].name;
                    ["unary.", "binary.", "tertiary."].iter().any(|k| name.starts_with(&format!("dx.op.{k}"))) && all(args)
                }
                Op::Phi(inc) => {
                    if m.non_const_phis.contains(&v) {
                        false
                    } else if inc.is_empty() {
                        true
                    } else {
                        inc.iter().any(|&(x, _)| walk(m, x, seen))
                    }
                }
                _ => false,
            };
            seen.insert(v, r);
            r
        }
        walk(self, v, &mut HashMap::new())
    }

    /// Whether `v` could fold to a compile-time f32 denormal constant under
    /// host LLVM constant folding (which evaluates IEEE rather than DAZ).
    /// Non-denormal 32-bit constants (`±0.0`, normals, `±inf`, `NaN`) and
    /// runtime values (including loop phis initialized to non-denormal
    /// constants like `0.0` or `1.0`) return `false`.
    pub fn maybe_denormal_constant(&self, v: V) -> bool {
        fn is_denormal_bits(bits: u32) -> bool {
            bits & 0x7F80_0000 == 0 && bits & 0x7FFF_FFFF != 0
        }
        fn walk(m: &Module, v: V, seen: &mut HashMap<V, bool>) -> bool {
            match v {
                V::Const(c) => match m.consts[c as usize] {
                    (ty, Const::Int(k)) if m.types[ty.0 as usize] == TypeDef::Int(32) => {
                        is_denormal_bits(k as u32)
                    }
                    (_, Const::Float(bits)) => is_denormal_bits(bits),
                    _ => true,
                },
                V::Inst(i) => {
                    if let Some(&r) = seen.get(&v) {
                        return r;
                    }
                    if seen.len() > 1024 {
                        return true;
                    }
                    seen.insert(v, true);
                    let r = match &m.insts[i as usize].op {
                        Op::Cast(Cast::Bitcast, a) => walk(m, *a, seen),
                        Op::Select(_, t, f) => walk(m, *t, seen) || walk(m, *f, seen),
                        Op::Phi(inc) => {
                            if inc.is_empty() {
                                !m.daz_safe_phis.contains(&v) && !m.non_const_phis.contains(&v)
                            } else {
                                inc.iter().any(|&(x, _)| walk(m, x, seen))
                            }
                        }
                        Op::Bin(..)
                        | Op::Cmp(..)
                        | Op::Cast(..)
                        | Op::Extract(..)
                        | Op::Call(..) => m.maybe_constant(v),
                        _ => false,
                    };
                    seen.insert(v, r);
                    r
                }
                _ => true,
            }
        }
        walk(self, v, &mut HashMap::new())
    }

    /// Whether `v` is a float add, subtract or multiply of type `ty`, or
    /// `dx.op.tertiary` FMad (46), with no operand [`Self::maybe_constant`]
    /// (the host's compiler folds `x * 1.0` and `x + -0.0` to `x`).
    pub fn arith_of_unknowns(&self, v: V, ty: Ty) -> bool {
        let V::Inst(i) = v else { return false };
        let inst = &self.insts[i as usize];
        let args = match &inst.op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv, a, b) => vec![*a, *b],
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.tertiary.") && self.int_value(args[0]) == Some(46) => args[1..].to_vec(),
            _ => return false,
        };
        inst.ty == ty && !args.iter().any(|&a| self.maybe_constant(a))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    #[cfg(test)]
    pub fn has_function(&self, name: &str) -> bool {
        self.func_ids.contains_key(name)
    }

    #[cfg(test)]
    pub fn has_i32_const(&self, v: u32) -> bool {
        let want = Const::Int(i64::from(v as i32));
        self.consts.iter().any(|(_, c)| *c == want)
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        let x = self.push(block, ty, Op::Extract(agg, index));
        let x = match self.chosen.get(&agg).copied() {
            Some((cond, other)) => {
                let y = self.push(block, ty, Op::Extract(other, index));
                self.select(block, cond, x, y)
            }
            None => x,
        };
        let tail = self.tails.get(&agg).and_then(|fields| *fields.get(index as usize)?);
        match tail {
            Some((cond, other)) => {
                let y = self.push(block, ty, Op::Extract(other, 0));
                self.select(block, cond, y, x)
            }
            None => x,
        }
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    /// Function-local scalar slot in address space 0, placed at the start of
    /// the entry block so host compilers promote it to SSA registers (`mem2reg`).
    pub fn alloca_entry(&mut self, elem: Ty) -> V {
        let ptr_ty = self.ptr_in(elem, 0);
        let one = self.i32(1);
        let id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ptr_ty,
            op: Op::Alloca(one),
        });
        let pos = self.blocks[0]
            .body
            .iter()
            .position(|&i| !matches!(self.insts[i as usize].op, Op::Alloca(_)))
            .unwrap_or(self.blocks[0].body.len());
        self.blocks[0].body.insert(pos, id);
        V::Inst(id)
    }
    /// Stores a constant initial `value` into an entry-block `alloca` slot,
    /// placed right after the entry block's leading `alloca` instructions so
    /// every path observes the initial value before any load.
    pub fn store_entry(&mut self, ptr: V, value: V) {
        let void = self.void();
        let id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: void,
            op: Op::Store(ptr, value),
        });
        let pos = self.blocks[0]
            .body
            .iter()
            .position(|&i| !matches!(self.insts[i as usize].op, Op::Alloca(_)))
            .unwrap_or(self.blocks[0].body.len());
        self.blocks[0].body.insert(pos, id);
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// Whether body instruction `i` is written even if nothing reads it: it
    /// has effects (stores, atomics, calls of operations that are neither
    /// read-none nor read-only).
    fn rooted(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => !matches!(self.funcs[*f as usize].attr, Some(Attr::ReadNone | Attr::ReadOnly)),
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            _ => false,
        }
    }

    /// What the instructions [`Module::write`] writes use, of what the
    /// shader flags declare (which must match it, or the validator refuses
    /// the module: "Flags must match usage").
    pub fn uses(&self) -> Uses {
        let plan = self.plan();
        let wide = |t: Ty| self.types[t.0 as usize] == TypeDef::Int(64);
        let mut u = Uses::default();
        for b in plan.layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().chain(&b.body).filter(|&&i| plan.live[i as usize]) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else { continue };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.createHandleFromHeap") {
                    // Arguments: opcode, index, sampler heap, non-uniform.
                    let sampler = args.get(2).and_then(|&a| self.int_value(a)).is_some_and(|x| x != 0);
                    u.heap |= !sampler;
                    u.sampler_heap |= sampler;
                }
                u.wave |= name.starts_with("dx.op.wave") || name.starts_with("dx.op.quad");
            }
        }
        u
    }

    /// Which instructions are written: those [`Module::rooted`], the
    /// branch conditions, and whatever they read, transitively (a phi or a
    /// value nothing reads is dropped: lowering makes size queries for
    /// descriptor words no path reads, 556 of ActivateRays' 587). A worklist
    /// visits each instruction once, so a long chain of merges costs one
    /// pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::with_capacity(self.insts.len().min(4096));
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in b.body.iter().filter(|&&i| self.rooted(i)) {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// Block `b`'s terminator, a branch on a constant taking its one edge
    /// (lowering leaves many: lane conditions structurisation knows, edges
    /// no lane takes).
    fn term(&self, b: usize) -> Option<Term> {
        match self.blocks[b].term {
            Some(Term::CondBr(c, t, f)) => match self.int_value(c) {
                Some(x) => Some(Term::Br(if x != 0 { t } else { f })),
                None => Some(Term::CondBr(c, t, f)),
            },
            t => t,
        }
    }

    /// Calls of functions named `name` that [`Module::write`] writes, and the
    /// blocks holding them.
    #[cfg(test)]
    pub fn written_call_blocks(&self, name: &str) -> Vec<usize> {
        let plan = self.plan();
        let mut blocks = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize]
                    && matches!(self.insts[i as usize].op, Op::Call(f, _) if self.funcs[f as usize].name == name)
                {
                    blocks.push(b);
                }
            }
        }
        blocks
    }

    /// Count calls reached only through one arm of a runtime branch.
    #[cfg(test)]
    pub fn guarded_call_count(&self, name: &str) -> usize {
        self.written_call_blocks(name).into_iter().filter(|&block| {
            let mut incoming = self.blocks.iter().filter_map(|b| match b.term {
                Some(Term::CondBr(_, a, b)) if a == block || b == block => Some(a != b),
                Some(Term::Br(to)) if to == block => Some(false),
                _ => None,
            });
            incoming.next() == Some(true) && incoming.next().is_none()
        }).count()
    }

    /// [`Module::written_call_blocks`] of the calls whose first operand
    /// after the `dx.op` opcode is `x`.
    #[cfg(test)]
    pub fn written_call_blocks_on(&self, name: &str, x: V) -> Vec<usize> {
        let plan = self.plan();
        let mut blocks = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize]
                    && matches!(&self.insts[i as usize].op, Op::Call(f, args) if self.funcs[*f as usize].name == name && args.get(1) == Some(&x))
                {
                    blocks.push(b);
                }
            }
        }
        blocks
    }

    /// Calls of functions named `name` that [`Module::write`] writes.
    #[cfg(test)]
    pub fn written_calls(&self, name: &str) -> usize {
        self.written_call_blocks(name).len()
    }

    /// Argument `arg` (the opcode is argument 0) of each written call of
    /// functions named `name`, as the 32 bits it holds where it is an
    /// expression over constants: i32 and i1 `bin`, `cmp` and `select`, bit
    /// casts between i32 and f32, and conversions of an i32 to f32. `None`
    /// for anything else, and for a shift by 32 or more anywhere in the
    /// expression, taken or not (LLVM leaves its result undefined).
    #[cfg(test)]
    pub fn constant_call_args(&self, name: &str, arg: usize) -> Vec<Option<u32>> {
        let plan = self.plan();
        let mut known = HashMap::new();
        let mut out = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize]
                    && let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == name
                {
                    out.push(self.constant_bits(args[arg], &mut known));
                }
            }
        }
        out
    }

    /// Mac: argument `arg` of each written call of functions named `name`
    /// where it is an integer constant of any width (an `i8` mask, say).
    #[cfg(test)]
    pub fn int_call_args(&self, name: &str, arg: usize) -> Vec<Option<i64>> {
        let plan = self.plan();
        let mut out = Vec::new();
        for &b in &plan.layout {
            for &i in &self.blocks[b].body {
                if plan.live[i as usize]
                    && let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == name
                {
                    out.push(self.int_value(args[arg]));
                }
            }
        }
        out
    }

    /// Mac: what `v` is made from, as far as integer and select arithmetic
    /// goes (a phi: the most of its incoming values; a loop's phi: other).
    /// `user` is the constant-buffer handle of the program's user data:
    /// fields of its `cbufferLoadLegacy` at a constant row are user data
    /// (the host has them at the draw); fields of another handle's at a
    /// constant row are of a constant buffer (title memory); anything else
    /// (other loads, calls, lane values) is other.
    #[cfg(test)]
    pub fn made_of(&self, v: V, user: Option<V>) -> MadeOf {
        self.made_of_in(v, user, &mut HashMap::new())
    }

    #[cfg(test)]
    fn made_of_in(&self, v: V, user: Option<V>, known: &mut HashMap<V, MadeOf>) -> MadeOf {
        let V::Inst(i) = v else {
            return match v {
                V::Const(_) => MadeOf::Constants,
                _ => MadeOf::Other,
            };
        };
        if let Some(&x) = known.get(&v) {
            return x;
        }
        // A cycle (a loop's phi) comes back here as other.
        known.insert(v, MadeOf::Other);
        let x = match &self.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                self.made_of_in(*a, user, known).max(self.made_of_in(*b, user, known))
            }
            Op::Cast(_, a) => self.made_of_in(*a, user, known),
            Op::Select(c, t, f) => [*c, *t, *f]
                .into_iter()
                .map(|x| self.made_of_in(x, user, known))
                .max()
                .unwrap_or(MadeOf::Other),
            Op::Phi(inc) => inc
                .iter()
                .map(|&(x, _)| self.made_of_in(x, user, known))
                .max()
                .unwrap_or(MadeOf::Other),
            Op::Extract(agg, _) => match *agg {
                V::Const(_) => MadeOf::Constants,
                V::Inst(j) => match &self.insts[j as usize].op {
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy")
                            && args.len() == 3
                            && self.int_value(args[2]).is_some() =>
                    {
                        if Some(args[1]) == user {
                            MadeOf::UserData
                        } else {
                            MadeOf::ConstantBuffer.max(self.handle_made_of(args[1], user, known))
                        }
                    }
                    // A dword of a raw buffer the handle names, at an
                    // offset made of what the host may have too.
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad") && args.len() >= 3 =>
                    {
                        MadeOf::ConstantBuffer
                            .max(self.handle_made_of(args[1], user, known))
                            .max(self.made_of_in(args[2], user, known))
                    }
                    _ => MadeOf::Other,
                },
                _ => MadeOf::Other,
            },
            _ => MadeOf::Other,
        };
        known.insert(v, x);
        x
    }

    /// Mac (prep115, host read marks): the 32-bit value `v` as programs the
    /// host can run at a draw (`super::host_slot`), one for each value a
    /// phi on the way may give (none of them a loop's): integer arithmetic,
    /// compares and selects over constants, the fields of the user data's
    /// `cbufferLoadLegacy` (`user`, at constant rows), those of the root
    /// constant buffers `roots` (root parameter, handle) at constant rows,
    /// and the dwords of `rawBufferLoad`s through heap handles at indices
    /// and offsets made of these. None where anything else goes in (other
    /// loads, lanes, divisions, shifts by amounts not constant below 32,
    /// other types), or past [`super::HOST_SLOT_CHOICES`] programs or
    /// [`super::HOST_SLOT_WORDS`] words a program.
    pub fn slot_programs(&self, v: V, user: Option<V>, roots: &[(u8, V)]) -> Option<Vec<Vec<u32>>> {
        let (mut on_path, mut known) = (Vec::new(), HashMap::new());
        self.slot_programs_in(v, (user, roots), &mut on_path, &mut known)
    }

    fn slot_programs_in(
        &self,
        v: V,
        inputs: (Option<V>, &[(u8, V)]),
        on_path: &mut Vec<V>,
        known: &mut HashMap<V, Vec<Vec<u32>>>,
    ) -> Option<Vec<Vec<u32>>> {
        // Programs found for a value hold no loop's phi (one ends the walk
        // with none), so they hold wherever the value is met again.
        if let Some(x) = known.get(&v) {
            return Some(x.clone());
        }
        let out = self.slot_programs_of(v, inputs, on_path, known)?;
        let fits = out.len() <= super::HOST_SLOT_CHOICES as usize
            && out.iter().all(|p| p.len() <= super::HOST_SLOT_WORDS as usize);
        if !fits {
            return None;
        }
        known.insert(v, out.clone());
        Some(out)
    }

    /// Every program of `parts` (each a choice of programs) one after the
    /// other, then `tail`: the cross product, within the cap.
    fn slot_join(parts: &[Vec<Vec<u32>>], tail: &[u32]) -> Option<Vec<Vec<u32>>> {
        let mut out: Vec<Vec<u32>> = vec![Vec::new()];
        for choices in parts {
            if out.len() * choices.len() > super::HOST_SLOT_CHOICES as usize {
                return None;
            }
            out = out.iter().flat_map(|head| choices.iter().map(move |c| [head.as_slice(), c].concat())).collect();
        }
        for p in &mut out {
            p.extend_from_slice(tail);
        }
        Some(out)
    }

    /// Whether handle `h` is the host's view-stride table (root SRV
    /// `t`[`super::VIEW_STRIDES`] in [`super::ROOT_CBV_SPACE`]).
    fn is_stride_table(&self, h: V) -> bool {
        let V::Inst(i) = h else { return false };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return false };
        let name = self.funcs[*f as usize].name.as_str();
        if name.starts_with("dx.op.annotateHandle") {
            return args.get(1).is_some_and(|&x| self.is_stride_table(x));
        }
        name.starts_with("dx.op.createHandleFromBinding")
            && args.get(1).and_then(|&b| self.binding(b)).is_some_and(|[low, _, space, class]| {
                low == u64::from(super::VIEW_STRIDES) && space == u64::from(super::ROOT_CBV_SPACE) && class == 0
            })
    }

    /// The heap index of a heap handle (`annotateHandle` of
    /// `createHandleFromHeap`, not of the sampler heap).
    fn heap_handle_index(&self, h: V) -> Option<V> {
        let V::Inst(i) = h else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let name = self.funcs[*f as usize].name.as_str();
        if name.starts_with("dx.op.annotateHandle") {
            return self.heap_handle_index(*args.get(1)?);
        }
        let sampler = self.int_value(*args.get(2)?)?;
        (name.starts_with("dx.op.createHandleFromHeap") && sampler == 0).then(|| args[1])
    }

    fn slot_programs_of(
        &self,
        v: V,
        inputs: (Option<V>, &[(u8, V)]),
        on_path: &mut Vec<V>,
        known: &mut HashMap<V, Vec<Vec<u32>>>,
    ) -> Option<Vec<Vec<u32>>> {
        use super::host_slot as op;
        let (user, roots) = inputs;
        let ty = |m: &Self, x: V| m.types[m.type_of(x).0 as usize].clone();
        let word = |t: TypeDef| matches!(t, TypeDef::Int(32) | TypeDef::Float);
        if !word(ty(self, v)) {
            return None;
        }
        let i = match v {
            V::Const(i) => {
                return match self.consts[i as usize].1 {
                    Const::Int(x) => Some(vec![vec![op::CONST, x as u32]]),
                    Const::Float(bits) => Some(vec![vec![op::CONST, bits]]),
                    _ => None,
                };
            }
            V::Inst(i) => i,
            _ => return None,
        };
        // A value that reaches itself is a loop's: no program.
        if on_path.contains(&v) {
            return None;
        }
        on_path.push(v);
        let cap = super::HOST_SLOT_CHOICES as usize;
        let int = |m: &Self, x: V| ty(m, x) == TypeDef::Int(32);
        let mut go = |x: V| self.slot_programs_in(x, inputs, on_path, known);
        let out = (|| match &self.insts[i as usize].op {
            Op::Bin(b, x, y) => {
                if !int(self, v) {
                    return None;
                }
                let code = match b {
                    Bin::Add => op::ADD,
                    Bin::Sub => op::SUB,
                    Bin::Mul => op::MUL,
                    Bin::And => op::AND,
                    Bin::Or => op::OR,
                    Bin::Xor => op::XOR,
                    Bin::Shl | Bin::LShr | Bin::AShr => {
                        // Only by a constant below 32 (folded here: lowering
                        // writes `n & 31` of constants): the GPU's answer
                        // for other amounts is the driver's.
                        let amount = match go(*y)?.as_slice() {
                            [p] if !p.iter().any(|&w| matches!(w, op::USER | op::LOAD_ROOT | op::LOAD_HEAP)) => {
                                op::run(p, &[])?
                            }
                            _ => return None,
                        };
                        if amount >= 32 {
                            return None;
                        }
                        let code = match b {
                            Bin::Shl => op::SHL,
                            Bin::LShr => op::LSHR,
                            _ => op::ASHR,
                        };
                        return Self::slot_join(&[go(*x)?], &[op::CONST, amount, code]);
                    }
                    Bin::UDiv | Bin::SDiv | Bin::URem => return None,
                };
                Self::slot_join(&[go(*x)?, go(*y)?], &[code])
            }
            // The same 32 bits as another type.
            Op::Cast(Cast::Bitcast, x) if word(ty(self, *x)) => go(*x),
            // A select on an integer compare: exact; on anything else,
            // each side (the host marks both).
            Op::Select(c, t, f) => {
                let cond = match *c {
                    V::Inst(k) => match &self.insts[k as usize].op {
                        Op::Cmp(p, a, b) if (32..=41).contains(p) && int(self, *a) => Some((*p, *a, *b)),
                        _ => None,
                    },
                    _ => None,
                };
                // umin and umax as a select of a compare's own operands
                // (the heap index clamp): one copy of each.
                if let Some((p, a, b)) = cond {
                    let code = match (p, (*t, *f) == (a, b), (*t, *f) == (b, a)) {
                        (34 | 35, true, _) | (36 | 37, _, true) => Some(op::UMAX),
                        (34 | 35, _, true) | (36 | 37, true, _) => Some(op::UMIN),
                        _ => None,
                    };
                    if let Some(code) = code {
                        return Self::slot_join(&[go(a)?, go(b)?], &[code]);
                    }
                }
                let (ts, fs) = (go(*t)?, go(*f)?);
                match cond {
                    Some((p, a, b)) => {
                        let (as_, bs) = (go(a)?, go(b)?);
                        Self::slot_join(&[as_, bs], &[op::CMP, u32::from(p)])
                            .and_then(|cs| Self::slot_join(&[cs, ts, fs], &[op::SEL]))
                    }
                    None => {
                        let mut out = ts;
                        out.extend(fs);
                        (out.len() <= cap).then_some(out)
                    }
                }
            }
            Op::Phi(incoming) => {
                let mut out: Vec<Vec<u32>> = Vec::new();
                for &(x, _) in incoming {
                    for p in go(x)? {
                        if !out.contains(&p) {
                            out.push(p);
                        }
                    }
                    if out.len() > cap {
                        return None;
                    }
                }
                Some(out)
            }
            Op::Extract(agg, field) => {
                let V::Inst(j) = *agg else { return None };
                let Op::Call(f, args) = &self.insts[j as usize].op else { return None };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.cbufferLoadLegacy") && args.len() == 3 {
                    let row = self.int_value(args[2]).and_then(|r| u32::try_from(r).ok())?;
                    if Some(args[1]) == user {
                        return Some(vec![vec![op::USER, row * 4 + field]]);
                    }
                    let &(param, _) = roots.iter().find(|r| r.1 == args[1])?;
                    return Some(vec![vec![op::CONST, 16 * row + 4 * field, op::LOAD_ROOT, u32::from(param)]]);
                }
                // A dword of a raw buffer the heap gives (the load's dword
                // `field`, four bytes on), or of the host's view-stride
                // table (buffer views at computed heap indices).
                if (name == "dx.op.rawBufferLoad.f32" || name == "dx.op.rawBufferLoad.i32") && args.len() == 6 {
                    if self.is_stride_table(args[1]) {
                        return Self::slot_join(&[go(args[2])?], &[op::CONST, 4 * field, op::ADD, op::STRIDE]);
                    }
                    let index = self.heap_handle_index(args[1])?;
                    let (indices, offsets) = (go(index)?, go(args[2])?);
                    return Self::slot_join(&[indices, offsets], &[op::CONST, 4 * field, op::ADD, op::LOAD_HEAP]);
                }
                None
            }
            _ => None,
        })();
        on_path.pop();
        out
    }

    /// Tests (mac, the marks census): `v`'s definition to `depth` levels,
    /// as text.
    #[cfg(test)]
    pub fn describe(&self, v: V, depth: u32) -> String {
        let V::Inst(i) = v else {
            return match v {
                V::Const(i) => format!("{:?}", self.consts[i as usize].1),
                _ => format!("{v:?}"),
            };
        };
        if depth == 0 {
            return "..".into();
        }
        let d = |x: V| self.describe(x, depth - 1);
        match &self.insts[i as usize].op {
            Op::Bin(b, x, y) => format!("{b:?}({}, {})", d(*x), d(*y)),
            Op::Cmp(p, x, y) => format!("Cmp{p}({}, {})", d(*x), d(*y)),
            Op::Cast(c, x) => format!("{c:?}({})", d(*x)),
            Op::Select(c, t, f) => format!("Select({}, {}, {})", d(*c), d(*t), d(*f)),
            Op::Extract(a, k) => format!("Extract{k}({})", d(*a)),
            Op::Call(f, args) => format!(
                "{}({})",
                self.funcs[*f as usize].name,
                args.iter().map(|&a| d(a)).collect::<Vec<_>>().join(", ")
            ),
            Op::Phi(inc) => format!("Phi[{}]({})", inc.len(), inc.iter().map(|&(x, _)| d(x)).collect::<Vec<_>>().join(", ")),
            Op::Load(x) => format!("Load({})", d(*x)),
            other => format!("{:?}", std::mem::discriminant(other)),
        }
    }

    /// Tests (mac, the marks census): a handle as [`Module::made_of`] sees
    /// it: a binding (a root view or constant buffer) is constant, a heap
    /// handle is made of its index; anything else is other.
    #[cfg(test)]
    fn handle_made_of(&self, h: V, user: Option<V>, known: &mut HashMap<V, MadeOf>) -> MadeOf {
        let V::Inst(i) = h else { return MadeOf::Other };
        match &self.insts[i as usize].op {
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.annotateHandle") {
                    self.handle_made_of(args[1], user, known)
                } else if name.starts_with("dx.op.createHandleFromBinding") {
                    // Title root views only (the host's own tables are in
                    // other spaces).
                    match self.binding(args[1]) {
                        Some([low, _, space, _])
                            if space == u64::from(super::ROOT_CBV_SPACE) && low != u64::from(super::VIEW_STRIDES) =>
                        {
                            MadeOf::Constants
                        }
                        _ => MadeOf::Other,
                    }
                } else if name.starts_with("dx.op.createHandleFromHeap") {
                    self.made_of_in(args[1], user, known)
                } else {
                    MadeOf::Other
                }
            }
            _ => MadeOf::Other,
        }
    }

    /// Mac: a `createHandleFromBinding`'s binding constant: lower and
    /// upper register, space and class.
    pub fn binding(&self, bind: V) -> Option<[u64; 4]> {
        let V::Const(i) = bind else { return None };
        let Const::Aggregate(fields) = &self.consts[i as usize].1 else { return None };
        let mut out = [0u64; 4];
        for (o, &f) in out.iter_mut().zip(fields.iter()) {
            *o = self.int_value(V::Const(f))? as u64;
        }
        (fields.len() == 4).then_some(out)
    }

    /// `v` as [`Module::constant_call_args`] works an argument out.
    #[cfg(test)]
    pub fn constant_value(&self, v: V) -> Option<u32> {
        self.constant_bits(v, &mut HashMap::new())
    }

    #[cfg(test)]
    fn constant_bits(&self, v: V, known: &mut HashMap<V, Option<u32>>) -> Option<u32> {
        if let Some(&x) = known.get(&v) {
            return x;
        }
        let bits = |ty: Ty| match self.types[ty.0 as usize] {
            TypeDef::Int(n @ (1 | 32)) => Some(n),
            _ => None,
        };
        let x = match v {
            V::Const(i) => match self.consts[i as usize] {
                (ty, Const::Int(x)) => {
                    bits(ty).map(|n| if n == 1 { x as u32 & 1 } else { x as u32 })
                }
                (_, Const::Float(x)) => Some(x),
                _ => None,
            },
            V::Inst(i) => {
                let inst = &self.insts[i as usize];
                match inst.op {
                    Op::Bin(op, a, b) => (|| {
                        let n = bits(inst.ty)?;
                        let (a, b) = (self.constant_bits(a, known)?, self.constant_bits(b, known)?);
                        let x = match op {
                            Bin::Add => a.wrapping_add(b),
                            Bin::Sub => a.wrapping_sub(b),
                            Bin::Mul => a.wrapping_mul(b),
                            Bin::Shl => a.checked_shl(b)?,
                            Bin::LShr => a.checked_shr(b)?,
                            Bin::AShr => (a as i32).checked_shr(b)? as u32,
                            Bin::And => a & b,
                            Bin::Or => a | b,
                            Bin::Xor => a ^ b,
                            Bin::UDiv | Bin::SDiv | Bin::URem => return None,
                        };
                        (n == 32 || matches!(op, Bin::And | Bin::Or | Bin::Xor)).then_some(x)
                    })(),
                    Op::Cmp(p, a, b) => (|| {
                        bits(self.type_of(a)).filter(|&n| n == 32)?;
                        let (a, b) = (self.constant_bits(a, known)?, self.constant_bits(b, known)?);
                        let (sa, sb) = (a as i32, b as i32);
                        Some(u32::from(match p {
                            pred::EQ => a == b,
                            pred::NE => a != b,
                            pred::IUGT => a > b,
                            pred::IUGE => a >= b,
                            pred::IULT => a < b,
                            pred::IULE => a <= b,
                            pred::SGT => sa > sb,
                            pred::SGE => sa >= sb,
                            pred::SLT => sa < sb,
                            pred::SLE => sa <= sb,
                            _ => return None,
                        }))
                    })(),
                    Op::Select(c, t, f) => (|| {
                        let c = self.constant_bits(c, known)?;
                        let (t, f) = (self.constant_bits(t, known)?, self.constant_bits(f, known)?);
                        Some(if c != 0 { t } else { f })
                    })(),
                    Op::Cast(Cast::Bitcast, a) => {
                        let both = [inst.ty, self.type_of(a)].iter().all(|t| {
                            matches!(self.types[t.0 as usize], TypeDef::Int(32) | TypeDef::Float)
                        });
                        if both {
                            self.constant_bits(a, known)
                        } else {
                            None
                        }
                    }
                    // An i32 as the nearest f32, as the CPU converts it.
                    Op::Cast(op @ (Cast::UiToFp | Cast::SiToFp), a) => (|| {
                        let int = self.types[self.type_of(a).0 as usize] == TypeDef::Int(32);
                        let float = self.types[inst.ty.0 as usize] == TypeDef::Float;
                        let a = self.constant_bits(a, known).filter(|_| int && float)?;
                        Some(if op == Cast::UiToFp {
                            (a as f32).to_bits()
                        } else {
                            (a as i32 as f32).to_bits()
                        })
                    })(),
                    _ => None,
                }
            }
            _ => None,
        };
        known.insert(v, x);
        x
    }

    /// The blocks, instructions (phis included) and conditional branches
    /// [`Module::write`] writes.
    #[cfg(test)]
    pub fn written_shape(&self) -> (usize, usize, usize) {
        let plan = self.plan();
        let mut shape = (plan.layout.len(), 0, 0);
        for &b in &plan.layout {
            let blk = &self.blocks[b];
            let live = |&&i: &&u32| plan.live[i as usize];
            shape.1 += blk.phis.iter().chain(&blk.body).filter(live).count();
            shape.2 += usize::from(matches!(self.term(b), Some(Term::CondBr(..))));
        }
        shape
    }

    /// The globals and functions [`Module::write`] declares, each kept
    /// one's new index and their number: functions declared and not called,
    /// and constant globals nothing reads, are left out (the validator
    /// refuses them).
    #[cfg(test)]
    fn kept(&self, plan: &Plan) -> ((Vec<u32>, u32), (Vec<u32>, u32)) {
        let k = self.kept_and_ids(plan, None);
        ((k.globals, k.global_count), (k.funcs, k.func_count))
    }

    /// Computes kept globals/functions and, in the same single pass over live
    /// instructions, 0-based instruction value offsets (`ids`, skipping void).
    fn kept_and_ids(&self, plan: &Plan, void_ty: Option<Ty>) -> KeptIds {
        let mut called = vec![false; self.funcs.len()];
        let mut read = vec![false; self.globals.len()];
        for m in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = m {
                read[*g as usize] = true;
            }
        }
        let scan_globals = self
            .globals
            .iter()
            .zip(&read)
            .any(|(g, &r)| g.init.is_some() && !r);
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = 0u32;
        let insts = &self.insts;
        if scan_globals {
            for &b_idx in &plan.layout {
                let b = &self.blocks[b_idx];
                for &i in b.phis.iter().chain(&b.body) {
                    if !plan.live[i as usize] {
                        continue;
                    }
                    let inst = &insts[i as usize];
                    if Some(inst.ty) != void_ty {
                        ids[i as usize] = next;
                        next += 1;
                    }
                    if let Op::Call(f, _) = inst.op {
                        called[f as usize] = true;
                    }
                    for_each_operand(&inst.op, |v| {
                        if let V::Global(g) = v {
                            read[g as usize] = true;
                        }
                    });
                }
            }
        } else {
            for &b_idx in &plan.layout {
                let b = &self.blocks[b_idx];
                for &i in b.phis.iter().chain(&b.body) {
                    if !plan.live[i as usize] {
                        continue;
                    }
                    let inst = &insts[i as usize];
                    if Some(inst.ty) != void_ty {
                        ids[i as usize] = next;
                        next += 1;
                    }
                    if let Op::Call(f, _) = inst.op {
                        called[f as usize] = true;
                    }
                }
            }
        }
        let number = |keep: &mut dyn Iterator<Item = bool>| {
            let mut n = 0;
            let ids = keep
                .map(|k| {
                    n += u32::from(k);
                    if k { n - 1 } else { u32::MAX }
                })
                .collect();
            (ids, n)
        };
        let (globals, global_count) = number(
            &mut self
                .globals
                .iter()
                .zip(&read)
                .map(|(g, &r)| g.init.is_none() || r),
        );
        let (funcs, func_count) =
            number(&mut self.funcs.iter().zip(&called).map(|(f, &c)| f.body || c));
        KeptIds {
            globals,
            global_count,
            funcs,
            func_count,
            inst_ids: ids,
        }
    }

    /// What [`Module::write`] writes: the instructions ([`Module::live`]),
    /// the blocks reached from the entry through terminators as
    /// [`Module::term`] gives them, in reverse postorder (every block after
    /// its forward predecessors: drivers take a branch to an earlier block
    /// for a loop's back edge), and the empty blocks folded away.
    ///
    /// An empty block (only a branch) with one predecessor is folded into
    /// it: the predecessor branches to its target instead. For an empty
    /// latch (a branch back to its loop header) this makes the exiting block
    /// the latch, as in DXC's loops (the AMD driver hangs on divergent loops
    /// otherwise); a forward one goes unless it splits a critical edge
    /// (lowering splits them so that loops have dedicated exits and
    /// preheaders, as DXC emits them), or its predecessor would reach the
    /// target twice (the target's phis have one entry per predecessor).
    fn plan(&self) -> Plan {
        let live = self.live();
        let n_blocks = self.blocks.len();
        let terms: Vec<Option<Term>> = (0..n_blocks).map(|b| self.term(b)).collect();
        let succs = |b: usize| successors(terms[b]);
        let mut seen = vec![false; n_blocks];
        let mut post = Vec::with_capacity(n_blocks);
        let mut stack = Vec::with_capacity(n_blocks.min(256));
        stack.push((0usize, 0usize));
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; n_blocks];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        let mut pred_count = vec![0u32; n_blocks];
        let mut first_pred = vec![0usize; n_blocks];
        for &b in &post {
            for &s in succs(b).iter() {
                if pred_count[s] == 0 {
                    first_pred[s] = b;
                }
                pred_count[s] += 1;
            }
        }
        let mut plan = Plan {
            live,
            seen,
            layout: Vec::new(),
            pos: Vec::new(),
            fold: vec![None; n_blocks],
            terms,
            target_pos: Vec::new(),
            src_pos: Vec::new(),
            succ_to: Vec::new(),
        };
        for &b in &post {
            let blk = &self.blocks[b];
            let empty = b != 0
                && blk
                    .phis
                    .iter()
                    .chain(&blk.body)
                    .all(|&i| !plan.live[i as usize]);
            if let Some(Term::Br(h)) = plan.terms[b]
                && empty
                && pred_count[b] == 1
                && plan.to(h) != b
            {
                let p = first_pred[b];
                plan.fold[b] = Some((p, h));
                let (from, at) = (plan.src(b), plan.to(h));
                let from_succs = successors(plan.terms[from]);
                let critical = from_succs.len() > 1 && pred_count[at] > 1 && pos[h] > pos[b];
                if critical
                    || from_succs.iter().filter(|&&s| plan.to(s) == at).count() != 1
                {
                    plan.fold[b] = None;
                }
            }
        }
        plan.layout = post
            .into_iter()
            .filter(|&b| plan.fold[b].is_none())
            .collect();
        pos.fill(u64::MAX);
        for (n, &b) in plan.layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        plan.pos = pos;
        plan.target_pos = (0..n_blocks).map(|b| plan.pos[plan.to(b)]).collect();
        plan.src_pos = (0..n_blocks).map(|b| plan.pos[plan.src(b)]).collect();
        plan.succ_to = (0..n_blocks)
            .map(|b| {
                if !plan.seen[b] {
                    return [u32::MAX, u32::MAX];
                }
                let s = successors(plan.terms[b]);
                let s0 = s.first().map_or(u32::MAX, |&t| plan.to(t) as u32);
                let s1 = s.get(1).map_or(u32::MAX, |&t| plan.to(t) as u32);
                [s0, s1]
            })
            .collect();
        plan
    }

    pub fn write(&self) -> Vec<u8> {
        let plan = self.plan();
        let (live, layout) = (&plan.live, &plan.layout);
        let void_ty = self.type_ids.get(&TypeDef::Void).copied().map(Ty);
        let KeptIds {
            globals: kept_globals,
            global_count: g_n,
            funcs: kept,
            func_count: n,
            inst_ids,
        } = self.kept_and_ids(&plan, void_ty);

        let mut w = Writer::with_capacity(self.insts.len() * 12 + 1024);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            let mut r = vec![id, 0xFFFF_FFFF];
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    let mut r = vec![0];
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record(19, &chars(n));
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    let mut r = vec![0, u64::from(ret.0)];
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record(2, &chars("dxil-ms-dx"));
        w.record(
            3,
            &chars(
                "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        );
        let first_const = u64::from(g_n) + u64::from(n);
        for g in self.globals.iter().zip(&kept_globals).filter(|(_, k)| **k != u32::MAX).map(|(g, _)| g) {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in self.funcs.iter().zip(&kept).filter(|(_, k)| **k != u32::MAX).map(|(f, _)| f) {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = g_n;
        let funcs = globals + n;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    let r: Vec<u64> = ids.iter().map(|&i| const_id(i)).collect();
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        let base = funcs + self.consts.len() as u32;
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => kept_globals[i as usize],
                V::Func(i) => globals + kept[i as usize],
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = inst_ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    base + id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record(1, &chars(s)),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    let r: Vec<u64> = ops
                        .iter()
                        .map(|o| o.map_or(0, |m| u64::from(m.0) + 1))
                        .collect();
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(4, &chars(name));
            let r: Vec<u64> = nodes.iter().map(|m| u64::from(m.0)).collect();
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            let mut r = vec![id as u64];
            r.extend(chars(kind));
            w.record(6, &r);
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().zip(&kept_globals).filter(|(_, k)| **k != u32::MAX).map(|(g, _)| &g.name);
        let kept_names = self.funcs.iter().zip(&kept).filter(|(_, k)| **k != u32::MAX).map(|(f, _)| &f.name);
        for (i, name) in names.chain(kept_names).enumerate() {
            let mut r = vec![i as u64];
            r.extend(chars(name));
            w.record(1, &r);
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // The operands of variable-length records, reused across them.
        let mut r: Vec<u64> = Vec::new();
        for &x in layout {
            let b = &self.blocks[x];
            if !b.phis.is_empty() {
                let mut cached_pair: Option<(usize, usize, bool, bool, u64, u64)> = None;
                for &i in &b.phis {
                    if !live[i as usize] {
                        continue;
                    }
                    let inst = &self.insts[i as usize];
                    if let Op::Phi(incoming) = &inst.op {
                        if let &[(v0, b0), (v1, b1)] = incoming.as_slice() {
                            let (e0, e1, s0, s1) = match cached_pair {
                                Some((cb0, cb1, ce0, ce1, cs0, cs1)) if cb0 == b0 && cb1 == b1 => {
                                    (ce0, ce1, cs0, cs1)
                                }
                                _ => {
                                    let e0 = plan.edge_fast(b0, x);
                                    let e1 = plan.edge_fast(b1, x);
                                    let s0 = plan.src_pos[b0];
                                    let s1 = plan.src_pos[b1];
                                    cached_pair = Some((b0, b1, e0, e1, s0, s1));
                                    (e0, e1, s0, s1)
                                }
                            };
                            let ty = u64::from(inst.ty.0);
                            match (e0, e1) {
                                (true, true) => w.record_phi2(
                                    ty,
                                    signed(i64::from(inst_id) - i64::from(abs(v0))),
                                    s0,
                                    signed(i64::from(inst_id) - i64::from(abs(v1))),
                                    s1,
                                ),
                                (true, false) => w.record(
                                    16,
                                    &[ty, signed(i64::from(inst_id) - i64::from(abs(v0))), s0],
                                ),
                                (false, true) => w.record(
                                    16,
                                    &[ty, signed(i64::from(inst_id) - i64::from(abs(v1))), s1],
                                ),
                                (false, false) => w.record(16, &[ty]),
                            }
                        } else {
                            r.clear();
                            r.push(u64::from(inst.ty.0));
                            for &(v, pb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, x))
                            {
                                r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                                r.push(plan.src_pos[pb]);
                            }
                            w.record(16, &r);
                        }
                    }
                    if Some(inst.ty) != void_ty {
                        inst_id += 1;
                    }
                }
            }
            for &i in &b.body {
                if !live[i as usize] {
                    continue;
                }
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, pb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, x)) {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(plan.src_pos[pb]);
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                    // LLVM 3.7 `FUNC_CODE_INST_ALLOCA` (19): pointer type, size
                    // type, absolute size value id, alignment `log2(4) + 1 = 3`.
                    Op::Alloca(size) => {
                        w.record(
                            19,
                            &[
                                u64::from(inst.ty.0),
                                u64::from(self.type_of(*size).0),
                                u64::from(abs(*size)),
                                3,
                            ],
                        );
                    }
                }
                if Some(inst.ty) != void_ty {
                    inst_id += 1;
                }
            }
            match plan.terms[x].expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[plan.target_pos[t]]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(
                        11,
                        &[
                            plan.target_pos[t],
                            plan.target_pos[f],
                            u64::from(inst_id - a),
                        ],
                    );
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// What the written instructions use of the features shader flags declare
/// ([`Module::uses`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Uses {
    /// Handles from the resource heap.
    pub heap: bool,
    /// Handles from the sampler heap.
    pub sampler_heap: bool,
    /// Wave and quad operations.
    pub wave: bool,
    /// 64-bit integers.
    pub int64: bool,
}

/// Kept globals/functions and 0-based live instruction offsets computed in one pass.
struct KeptIds {
    globals: Vec<u32>,
    global_count: u32,
    funcs: Vec<u32>,
    func_count: u32,
    inst_ids: Vec<u32>,
}

/// What [`Module::write`] writes ([`Module::plan`]).
struct Plan {
    /// Per instruction: written.
    live: Vec<bool>,
    /// Per block: reached from the entry.
    seen: Vec<bool>,
    /// The blocks written, in order.
    layout: Vec<usize>,
    /// Per block: its place in `layout` (`u64::MAX` if not written).
    pos: Vec<u64>,
    /// Per folded block: its one predecessor and its target.
    fold: Vec<Option<(usize, usize)>>,
    /// Per block: resolved terminator (constant branches folded).
    terms: Vec<Option<Term>>,
    /// Per block: layout position of `to(b)`.
    target_pos: Vec<u64>,
    /// Per block: layout position of `src(b)`.
    src_pos: Vec<u64>,
    /// Per block: resolved target block indices of up to 2 successors (`u32::MAX` if absent/unseen).
    succ_to: Vec<[u32; 2]>,
}

impl Plan {
    /// The block a branch to `t` lands in (through folded blocks).
    fn to(&self, mut t: usize) -> usize {
        while let Some((_, h)) = self.fold[t] {
            t = h;
        }
        t
    }

    /// The block an edge from `b` leaves from (through folded blocks).
    fn src(&self, mut b: usize) -> usize {
        while let Some((p, _)) = self.fold[b] {
            b = p;
        }
        b
    }

    /// Whether a phi of block `x` keeps its entry from block `b` (O(1) lookup).
    #[inline(always)]
    fn edge_fast(&self, b: usize, x: usize) -> bool {
        let [s0, s1] = self.succ_to[b];
        let x = x as u32;
        s0 == x || s1 == x
    }

    /// Whether a phi of block `x` keeps its entry from block `b`: the edge
    /// is still there (not a constant branch's other edge, not from a block
    /// left out).
    #[cfg(test)]
    fn edge(&self, m: &Module, b: usize, x: usize) -> bool {
        let slow = self.seen[b] && successors(m.term(b)).iter().any(|&s| self.to(s) == x);
        debug_assert_eq!(slow, self.edge_fast(b, x));
        slow
    }
}

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) | Op::Alloca(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0, written
/// directly into the output byte vector so [`Writer::finish`] needs no copy.
struct Writer {
    bytes: Vec<u8>,
    cur: u64,
    bits: u32,
    cur_width: u32,
    /// Per open block: abbreviation width, byte offset after its length word.
    stack: Vec<(u32, usize)>,
}

impl Default for Writer {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

#[inline(always)]
fn push_bits(bytes: &mut Vec<u8>, cur: &mut u64, bits: &mut u32, v: u64, width: u32) {
    *cur |= v << *bits;
    *bits += width;
    if *bits >= 32 {
        bytes.extend_from_slice(&(*cur as u32).to_le_bytes());
        *cur >>= 32;
        *bits -= 32;
    }
}

#[inline(always)]
fn push_vbr6(bytes: &mut Vec<u8>, cur: &mut u64, bits: &mut u32, mut v: u64) {
    if v < 32 {
        push_bits(bytes, cur, bits, v, 6);
    } else if v < 1024 {
        let enc = (v & 31) | 32 | ((v >> 5) << 6);
        push_bits(bytes, cur, bits, enc, 12);
    } else if v < 32768 {
        let enc = (v & 31) | 32 | (((v >> 5) & 31 | 32) << 6) | ((v >> 10) << 12);
        push_bits(bytes, cur, bits, enc, 18);
    } else if v < 1_048_576 {
        let enc = (v & 31)
            | 32
            | (((v >> 5) & 31 | 32) << 6)
            | (((v >> 10) & 31 | 32) << 12)
            | ((v >> 15) << 18);
        push_bits(bytes, cur, bits, enc, 24);
    } else {
        while v >= 32 {
            push_bits(bytes, cur, bits, (v & 31) | 32, 6);
            v >>= 5;
        }
        push_bits(bytes, cur, bits, v, 6);
    }
}

impl Writer {
    fn with_capacity(bytes_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes_cap),
            cur: 0,
            bits: 0,
            cur_width: 2,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline(always)]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width == 64 || v >> width == 0);
        push_bits(&mut self.bytes, &mut self.cur, &mut self.bits, v, width);
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.bytes
                .extend_from_slice(&(self.cur as u32).to_le_bytes());
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.cur_width); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        self.stack.push((width, self.bytes.len()));
        self.cur_width = width;
    }

    fn exit(&mut self) {
        self.emit(0, self.cur_width); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        let words = ((self.bytes.len() - start) / 4) as u32;
        self.bytes[start - 4..start].copy_from_slice(&words.to_le_bytes());
        self.cur_width = self.stack.last().map_or(2, |b| b.0);
    }

    /// Fast path for a 2-predecessor PHI record (`code = 16`, `ops.len = 5`)
    /// inside `FUNCTION_BLOCK` (`cur_width == 4`).
    #[inline(always)]
    fn record_phi2(&mut self, ty: u64, v0: u64, b0: u64, v1: u64, b1: u64) {
        // HDR below is built for abbreviation width 4 (FUNCTION_BLOCK's).
        debug_assert_eq!(self.cur_width, 4);
        let bytes = &mut self.bytes;
        let mut cur = self.cur;
        let mut bits = self.bits;
        // Header: abbrev=3 (4b) | code=16 (6b) | n=5 (6b) = 16 bits.
        const HDR: u64 = 3 | (16 << 4) | (5 << 10);
        if ty < 32 {
            push_bits(bytes, &mut cur, &mut bits, HDR | (ty << 16), 22);
        } else {
            push_bits(bytes, &mut cur, &mut bits, HDR, 16);
            push_vbr6(bytes, &mut cur, &mut bits, ty);
        }
        push_vbr6(bytes, &mut cur, &mut bits, v0);
        push_vbr6(bytes, &mut cur, &mut bits, b0);
        push_vbr6(bytes, &mut cur, &mut bits, v1);
        push_vbr6(bytes, &mut cur, &mut bits, b1);
        self.cur = cur;
        self.bits = bits;
    }

    /// An unabbreviated record.
    #[inline]
    fn record(&mut self, code: u64, ops: &[u64]) {
        let bytes = &mut self.bytes;
        let mut cur = self.cur;
        let mut bits = self.bits;
        let width = self.cur_width;
        let n = ops.len() as u64;
        if code < 32 && n < 32 {
            let hdr = 3u64 | (code << width) | (n << (width + 6));
            push_bits(bytes, &mut cur, &mut bits, hdr, width + 12);
        } else {
            push_bits(bytes, &mut cur, &mut bits, 3, width);
            push_vbr6(bytes, &mut cur, &mut bits, code);
            push_vbr6(bytes, &mut cur, &mut bits, n);
        }
        for &o in ops {
            push_vbr6(bytes, &mut cur, &mut bits, o);
        }
        self.cur = cur;
        self.bits = bits;
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbr_and_blocks() {
        let mut w = Writer::default();
        w.vbr(5, 6);
        w.vbr(100, 6); // two chunks: 100 = 0b1100100 -> 0b100100 | 32, then 3
        assert_eq!(w.cur, 5 | (0b10_0100 << 6) | (3 << 12));
        let mut w = Writer::default();
        w.enter(8, 3);
        w.record(1, &[1]);
        w.exit();
        let bytes = w.finish();
        // header word, length word, one record word, end word.
        assert_eq!(bytes.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(signed(-3), 7);
        assert_eq!(signed(2), 4);
    }

    /// A structured shader's shape: `stages` if/else diamonds in a row, each
    /// merge with one phi per register (as the lowering makes them), then a
    /// loop, and a tail that reads only the first `read` registers.
    fn synthetic(regs: usize, stages: usize, read: usize) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let mut b = m.new_block();
        let mut cur: Vec<V> = (0..regs).map(|r| m.i32(r as u32)).collect();
        for s in 0..stages {
            let c = m.cmp(b, pred::EQ, cur[0], cur[s % regs]);
            let (t, e, j) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, t, e));
            let x = m.call(t, f, vec![cur[s % regs], cur[(s + 1) % regs]]);
            m.terminate(t, Term::Br(j));
            m.terminate(e, Term::Br(j));
            cur = (0..regs)
                .map(|r| {
                    let p = m.phi(j, i32t);
                    let tv = if r == s % regs { x } else { cur[r] };
                    m.set_phi(p, vec![(tv, t), (cur[r], e)]);
                    p
                })
                .collect();
            b = j;
        }
        // A loop: header phis fed back from an empty latch (which is folded).
        let (head, body, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let phis: Vec<V> = (0..regs).map(|_| m.phi(head, i32t)).collect();
        let one = m.i32(1);
        let stepped: Vec<V> = phis
            .iter()
            .map(|&p| m.bin(body, Bin::Add, p, one))
            .collect();
        let c = m.cmp(body, pred::IULT, stepped[0], cur[0]);
        m.terminate(head, Term::Br(body));
        m.terminate(body, Term::CondBr(c, latch, exit));
        m.terminate(latch, Term::Br(head));
        for r in 0..regs {
            m.set_phi(phis[r], vec![(cur[r], b), (stepped[r], latch)]);
        }
        let mut acc = stepped[0];
        for &v in &stepped[1..read.max(1)] {
            acc = m.bin(exit, Bin::Add, acc, v);
        }
        // What the program does with it (a store, say): the rest is live
        // because this reads it.
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let _ = m.call(exit, sink, vec![acc, cur[0]]);
        m.terminate(exit, Term::Ret);
        m
    }

    /// FNV-1a, to pin a written module's exact bytes.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Liveness as `write` computed it before the worklist: whole passes over
    /// the instructions until one changes nothing.
    fn live_by_passes(m: &Module) -> Vec<bool> {
        let mut live = vec![false; m.insts.len()];
        for b in &m.blocks {
            for &i in b.body.iter().filter(|&&i| m.rooted(i)) {
                live[i as usize] = true;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                live[c as usize] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in m.insts.iter().enumerate() {
                if live[i] {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v
                            && !live[j as usize]
                        {
                            live[j as usize] = true;
                            changed = true;
                        }
                    });
                }
            }
        }
        live
    }

    #[test]
    fn worklist_liveness_matches_passes() {
        for (regs, stages, read) in [(1, 0, 1), (1, 1, 1), (4, 3, 1), (8, 17, 3), (16, 40, 16)] {
            let m = synthetic(regs, stages, read);
            let live = m.live();
            assert_eq!(live, live_by_passes(&m), "{regs} regs x {stages} stages");
        }
    }

    #[test]
    fn unread_phis_are_dropped() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, join) = (m.new_block(), m.new_block());
        let (a, b) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(join));
        let read = m.phi(join, i32t);
        let unread = m.phi(join, i32t);
        // A cycle of phis that only feed each other stays dead.
        let cyc_a = m.phi(join, i32t);
        let cyc_b = m.phi(join, i32t);
        m.set_phi(read, vec![(a, entry)]);
        m.set_phi(unread, vec![(b, entry)]);
        m.set_phi(cyc_a, vec![(cyc_b, entry)]);
        m.set_phi(cyc_b, vec![(cyc_a, entry)]);
        let sum = m.bin(join, Bin::Add, read, b);
        // An unread sum would be dropped too: a store keeps it.
        let void = m.void();
        let sink_ty = m.func_ty(void, vec![i32t]);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let _ = m.call(join, sink, vec![sum]);
        m.terminate(join, Term::Ret);
        let ids = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        };
        let live = m.live();
        assert!(live[ids(read)] && live[ids(sum)]);
        assert!(!live[ids(unread)] && !live[ids(cyc_a)] && !live[ids(cyc_b)]);
        assert_eq!(live, live_by_passes(&m));
    }

    #[test]
    fn empty_latch_with_dead_phis_is_folded() {
        // Two identical loops except one has an unread phi in its empty latch;
        // both must fold the latch and emit identical bitcode.
        let build = |with_dead_phi: bool| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(void, vec![i32t]);
            let f = m.function("sink", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, head, body, latch, exit) = (
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
            );
            let (z, one, ten) = (m.i32(0), m.i32(1), m.i32(10));
            m.terminate(entry, Term::Br(head));
            let i = m.phi(head, i32t);
            m.terminate(head, Term::Br(body));
            let next = m.bin(body, Bin::Add, i, one);
            let cond = m.cmp(body, pred::IULT, next, ten);
            m.terminate(body, Term::CondBr(cond, latch, exit));
            if with_dead_phi {
                let dead = m.phi(latch, i32t);
                m.set_phi(dead, vec![(next, body)]);
            }
            m.terminate(latch, Term::Br(head));
            m.set_phi(i, vec![(z, entry), (next, latch)]);
            let _ = m.call(exit, f, vec![next]);
            m.terminate(exit, Term::Ret);
            m.write()
        };
        assert_eq!(build(false), build(true));
    }

    /// A module with `main`, `n` blocks and a call with effects to keep
    /// values alive (what a store does).
    fn module(n: usize) -> (Module, Vec<usize>, V) {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let ty = m.func_ty(void, vec![i32t]);
        let sink = m.function("dx.op.sink", ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let blocks = (0..n).map(|_| m.new_block()).collect();
        (m, blocks, sink)
    }

    /// A branch on a constant takes its one edge: what only the other side
    /// reaches is not written, and a phi loses that side's entry and keeps
    /// the others.
    #[test]
    fn a_constant_branch_drops_its_other_side_and_that_side_s_phi_entry() {
        let (mut m, b, sink) = module(6);
        let [entry, p, q, a, dead, join] = b[..] else { unreachable!() };
        let i32t = m.int(32);
        let (one, two, three) = (m.i32(1), m.i32(2), m.i32(3));
        let x = m.cmp(entry, pred::EQ, one, two);
        m.terminate(entry, Term::CondBr(x, p, q));
        let t = m.bool(true);
        m.terminate(p, Term::CondBr(t, a, dead));
        m.terminate(q, Term::Br(join));
        let _ = m.call(a, sink, vec![one]);
        m.terminate(a, Term::Br(join));
        let _ = m.call(dead, sink, vec![two]);
        m.terminate(dead, Term::Br(join));
        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(one, a), (two, dead), (three, q)]);
        let _ = m.call(join, sink, vec![phi]);
        m.terminate(join, Term::Ret);
        let plan = m.plan();
        assert!(!plan.seen[dead] && !plan.layout.contains(&dead));
        assert!(!plan.edge(&m, dead, join), "the dead side's entry goes");
        assert!(plan.edge(&m, a, join) && plan.edge(&m, q, join), "the others stay");
        // `q` splits a critical edge (entry has two successors, the join
        // two predecessors): it stays.
        assert_eq!(plan.fold[q], None);
        let _ = m.write();
    }

    /// A loop whose back edge is a constant branch's other edge is no loop:
    /// the latch is not written and the header's phi keeps the entry's
    /// value only.
    #[test]
    fn a_loop_whose_back_edge_is_never_taken() {
        let (mut m, b, sink) = module(4);
        let [entry, head, latch, exit] = b[..] else { unreachable!() };
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        m.terminate(entry, Term::Br(head));
        let i = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, i, one);
        let f = m.bool(false);
        m.terminate(head, Term::CondBr(f, latch, exit));
        m.terminate(latch, Term::Br(head));
        m.set_phi(i, vec![(zero, entry), (next, latch)]);
        let _ = m.call(exit, sink, vec![next]);
        m.terminate(exit, Term::Ret);
        let plan = m.plan();
        assert!(!plan.seen[latch]);
        assert!(plan.edge(&m, entry, head) && !plan.edge(&m, latch, head));
        assert_eq!(plan.layout, [entry, head, exit]);
        let _ = m.write();
    }

    /// An empty block that is a phi's predecessor: folded only where its
    /// predecessor then reaches the phi's block once, the phi's entry then
    /// coming from that predecessor.
    #[test]
    fn empty_blocks_before_a_phi_fold_only_where_the_entry_can_move() {
        let (mut m, b, sink) = module(7);
        let [entry, f, t, p2, f2, q2, t2] = b[..] else { unreachable!() };
        let i32t = m.int(32);
        let (one, two) = (m.i32(1), m.i32(2));
        // entry branches to `t` both directly and through empty `f`, with
        // different values: `f` stays.
        let x = m.cmp(entry, pred::EQ, one, two);
        m.terminate(entry, Term::CondBr(x, f, t));
        m.terminate(f, Term::Br(t));
        let phi = m.phi(t, i32t);
        m.set_phi(phi, vec![(one, entry), (two, f)]);
        let _ = m.call(t, sink, vec![phi]);
        let y = m.cmp(t, pred::EQ, phi, two);
        m.terminate(t, Term::CondBr(y, p2, q2));
        // `p2` reaches `t2` only through empty `f2`, which has one
        // predecessor and splits no critical edge: folded, its entry now
        // `p2`'s.
        let _ = m.call(p2, sink, vec![one]);
        m.terminate(p2, Term::Br(f2));
        m.terminate(f2, Term::Br(t2));
        let _ = m.call(q2, sink, vec![two]);
        m.terminate(q2, Term::Br(t2));
        let phi2 = m.phi(t2, i32t);
        m.set_phi(phi2, vec![(one, f2), (two, q2)]);
        let _ = m.call(t2, sink, vec![phi2]);
        m.terminate(t2, Term::Ret);
        let plan = m.plan();
        assert_eq!(plan.fold[f], None);
        assert_eq!(plan.fold[f2], Some((p2, t2)));
        assert_eq!((plan.src(f2), plan.to(f2)), (p2, t2));
        assert!(plan.edge(&m, f2, t2) && plan.edge(&m, q2, t2));
        assert!(!plan.layout.contains(&f2));
        let _ = m.write();
    }

    /// A value only a dropped value reads is dropped too; operations with
    /// effects (calls neither read-none nor read-only: stores, atomics,
    /// discard, barriers, marks; stores and atomic instructions) never are.
    #[test]
    fn only_values_with_effects_or_readers_are_written() {
        let (mut m, b, sink) = module(1);
        let entry = b[0];
        let (i32t, void) = (m.int(32), m.void());
        let ty = m.func_ty(i32t, vec![i32t]);
        let pure = m.function("dx.op.pure", ty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.reads", ty, Some(Attr::ReadOnly), false);
        let barrier_ty = m.func_ty(void, vec![i32t]);
        let barrier = m.function("dx.op.barrier", barrier_ty, Some(Attr::NoDuplicate), false);
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.bin(entry, Bin::Add, one, two);
        let unread = m.bin(entry, Bin::Mul, x, two);
        let p = m.call(entry, pure, vec![one]);
        let r = m.call(entry, reads, vec![one]);
        let kept = m.bin(entry, Bin::Sub, two, one);
        let s = m.call(entry, sink, vec![kept]);
        let bar = m.call(entry, barrier, vec![one]);
        let cell = m.global("cell", i32t, 3);
        m.store(entry, cell, one);
        let old = m.atomic(entry, Rmw::Add, cell, two);
        m.terminate(entry, Term::Ret);
        let live = m.live();
        let at = |v: V| match v {
            V::Inst(i) => live[i as usize],
            _ => unreachable!(),
        };
        assert!(!at(x) && !at(unread) && !at(p) && !at(r), "unread pure values");
        assert!(at(kept) && at(s) && at(bar) && at(old), "effects and what they read");
        // The store has no value of its own: it is the instruction after the
        // atomic's operand list, kept as its body entry.
        let store = m.blocks[entry].body.iter().any(|&i| matches!(m.insts[i as usize].op, Op::Store(..)) && live[i as usize]);
        assert!(store);
        let _ = m.write();
    }

    /// A constant global only dropped values read is not declared; one a
    /// written load reads is.
    #[test]
    fn constant_globals_nothing_reads_are_left_out() {
        let (mut m, b, sink) = module(1);
        let entry = b[0];
        let i32t = m.int(32);
        let arr = m.array(2, i32t);
        let (one, two) = (m.i32(1), m.i32(2));
        let init = m.aggregate(arr, &[one, two]);
        let unread = m.constant_global("unread", init);
        let read = m.constant_global("read", init);
        let zero = m.i32(0);
        let p = m.element(entry, unread, zero);
        let _ = m.load(entry, p);
        let q = m.element(entry, read, one);
        let x = m.load(entry, q);
        let _ = m.call(entry, sink, vec![x]);
        m.terminate(entry, Term::Ret);
        let plan = m.plan();
        let ((globals, n), _) = m.kept(&plan);
        let (V::Global(u), V::Global(r)) = (unread, read) else { unreachable!() };
        assert_eq!((globals[u as usize], globals[r as usize], n), (u32::MAX, 0, 1));
        let _ = m.write();
    }

    /// What the shader flags declare is what written instructions use: a
    /// heap handle or a 64-bit operation only a dropped value or a never
    /// taken edge reaches counts for nothing.
    #[test]
    fn uses_count_only_what_is_written() {
        let (mut m, b, sink) = module(3);
        let [entry, live, dead] = b[..] else { unreachable!() };
        let (i32t, i64t, handle_t) = (m.int(32), m.int(64), m.int(8));
        let i1t = m.int(1);
        let heap_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let (op, zero, no) = (m.i32(218), m.i32(0), m.bool(false));
        let yes = m.bool(true);
        // An unread heap handle and 64-bit add where the program goes; a
        // read sampler-heap handle behind a constant branch's other edge.
        let _ = m.call(entry, heap, vec![op, zero, no, no]);
        let five = m.int_const(i64t, 5);
        let _ = m.bin(entry, Bin::Add, five, five);
        m.terminate(entry, Term::CondBr(yes, live, dead));
        let one = m.i32(1);
        let _ = m.call(live, sink, vec![one]);
        m.terminate(live, Term::Ret);
        let h = m.call(dead, heap, vec![op, zero, yes, no]);
        let _ = m.call(dead, sink, vec![one]);
        let _ = h;
        m.terminate(dead, Term::Ret);
        assert_eq!(m.uses(), Uses::default());
        // Read where the program goes: counted.
        let h = m.call(live, heap, vec![op, zero, no, no]);
        let wide = m.bin(live, Bin::Add, five, five);
        let t = m.cast(live, Cast::Trunc, wide, i32t);
        let _ = (m.call(live, sink, vec![t]), h);
        let u = m.uses();
        assert!(u.int64 && !u.heap && !u.sampler_heap, "{u:?}");
    }

    #[test]
    fn successors_of_each_terminator() {
        assert!(successors(None).is_empty());
        assert!(successors(Some(Term::Ret)).is_empty());
        assert_eq!(&*successors(Some(Term::Br(7))), &[7]);
        assert_eq!(&*successors(Some(Term::CondBr(V::Const(0), 3, 5))), &[3, 5]);
    }

    /// Types and constants are numbered as they are first made, and asking
    /// again (an aggregate included) finds the same one.
    #[test]
    fn types_and_constants_are_numbered_in_first_interning_order() {
        let mut m = Module::default();
        let (i32t, f32t) = (m.int(32), m.float());
        let (a, b, c) = (m.i32(7), m.f32(7), m.i32(9));
        let table = m.array(2, i32t);
        let (t1, t2) = (m.aggregate(table, &[a, c]), m.aggregate(table, &[c, a]));
        assert_eq!([i32t, f32t, table], [Ty(0), Ty(1), Ty(2)]);
        assert_eq!([a, b, c, t1, t2], [0, 1, 2, 3, 4].map(V::Const));
        assert_eq!(
            (m.int(32), m.float(), m.array(2, i32t)),
            (i32t, f32t, table)
        );
        assert_eq!([m.i32(7), m.f32(7), m.i32(9)], [a, b, c]);
        assert_eq!(m.aggregate(table, &[c, a]), t2);
        assert_eq!(m.aggregate(table, &[a, c]), t1);
        assert_eq!((m.types.len(), m.consts.len()), (3, 5));
    }

    /// The written bytes are pinned (anew when the writer began to drop
    /// unread values: the module's last call became one with effects).
    #[test]
    fn written_bytes_unchanged() {
        for ((regs, stages, read), len, hash) in [
            ((64, 64, 64), 38_956, 0xf0d5_9e83_b39d_a635),
            ((128, 256, 32), 252_532, 0x5961_0d0b_12c3_4414),
        ] {
            let bytes = synthetic(regs, stages, read).write();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, hash), "{regs}x{stages}");
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p gdk-shader bitcode -- --ignored --nocapture"]
    fn bench_write() {
        for (regs, stages, read) in [(64, 64, 64), (128, 256, 32), (256, 512, 256)] {
            let m = synthetic(regs, stages, read);
            let bytes = m.write();
            let runs = 5;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                std::hint::black_box(m.write());
            }
            let per = t.elapsed() / runs;
            println!(
                "write {regs} regs x {stages} stages ({} insts): {per:?}, {} bytes, fnv {:#018x}",
                m.insts.len(),
                bytes.len(),
                fnv(&bytes)
            );
        }
    }
}
