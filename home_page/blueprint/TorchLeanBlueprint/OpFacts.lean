import Lean
-- Every module that registers an operator certificate, so that `certificates` sees all of them,
-- and the definitions the facts are read off.
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Op.Certificates
import TorchLean.NN.Op.Pointwise.Everywhere
import TorchLean.NN.Op.Pointwise.Domain
import TorchLean.NN.Op.Pointwise.Binary
import TorchLean.NN.Op.Pointwise.ForwardMode
import TorchLean.NN.Op.Softmax
import TorchLean.NN.Op.LayerNorm
import TorchLean.NN.Op.BatchNorm
import TorchLean.NN.Op.Attention
import TorchLean.NN.Op.Complex
import TorchLean.NN.Op.Conv
import TorchLean.NN.Op.Elementwise
import TorchLean.NN.Op.Fourier
import TorchLean.NN.Op.Frexp
import TorchLean.NN.Op.Loss
import TorchLean.NN.Op.Matmul
import TorchLean.NN.Op.Order
import TorchLean.NN.Op.Piecewise
import TorchLean.NN.Op.Pool
import TorchLean.NN.Op.Power
import TorchLean.NN.Op.Rounding
import TorchLean.NN.Op.Scan
import TorchLean.NN.Op.Scatter
import TorchLean.NN.Op.Select
import TorchLean.NN.Op.Special
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax.FDeriv
import TorchLean.Verify.NumericalCertificate.Enclosure
import TorchLean.Tensor.Op.Need
import TorchLean.NN.LibTorch.Kernel
import TorchLean.NN.LibTorch.Generated
import TorchLean.Verify.CROWN.Op.Cert
import TorchLean.Verify.CROWN.Op.ExecCROWN
-- Every module with a `#roundoff_coverage` command, so that the roundoff cells see all of them.
import TorchLean.Verify.Coverage.Elementwise.Activation
import TorchLean.Verify.Coverage.Elementwise.Arithmetic
import TorchLean.Verify.Coverage.Elementwise.MulDivJet
import TorchLean.Verify.Coverage.Elementwise.Rounding
import TorchLean.Verify.Coverage.Elementwise.Selection
import TorchLean.Verify.Coverage.Elementwise.Sigmoid
import TorchLean.Verify.Coverage.Elementwise.Transcendental
import TorchLean.Verify.Coverage.Indexing.Masking
import TorchLean.Verify.Coverage.Indexing.Movement
import TorchLean.Verify.Coverage.Indexing.Reduction
import TorchLean.Verify.Coverage.Indexing.Signal
import TorchLean.Verify.Coverage.Layers.Attention
import TorchLean.Verify.Coverage.Layers.BatchNorm
import TorchLean.Verify.Coverage.Layers.Comparison
import TorchLean.Verify.Coverage.Layers.Convolution
import TorchLean.Verify.Coverage.Layers.LayerNorm
import TorchLean.Verify.Coverage.Layers.Linear
import TorchLean.Verify.Coverage.Layers.MultiheadAttention
import TorchLean.Verify.Coverage.Layers.Ordering
import TorchLean.Verify.Coverage.Layers.Pooling
import TorchLean.Verify.Coverage.Layers.Random
import TorchLean.Verify.Coverage.Layers.ScaledDotProductAttention
import TorchLean.Verify.Coverage.Layers.ScaledMatmul
import TorchLean.Verify.Coverage.Layers.Softmax
import TorchLean.Verify.Coverage.Layers.Structure
import TorchLean.Verify.Coverage.Losses.CrossEntropy
import TorchLean.Verify.Coverage.Losses.Distillation
import TorchLean.Verify.Coverage.Losses.Likelihood
import TorchLean.Verify.Coverage.Losses.Margin
import TorchLean.Verify.Coverage.Losses.Regression
import TorchLean.Verify.Coverage.Ordering
import TorchLean.Verify.Coverage.Pointwise.Arithmetic
import TorchLean.Verify.Coverage.Pointwise.Comparison
import TorchLean.Verify.Coverage.Pointwise.Rounding
import TorchLean.Verify.Coverage.Pointwise.Selection
import TorchLean.Verify.Coverage.Pointwise.Transcendental
import TorchLean.Verify.Coverage.Structure
import TorchLean.Verify.Coverage.TapeOperations
import TorchLean.Verify.Coverage.TensorComposites.Attention
import TorchLean.Verify.Coverage.TensorComposites.Embedding
import TorchLean.Verify.Coverage.TensorComposites.Loss
import TorchLean.Verify.Coverage.TensorComposites.Normalization
import TorchLean.Verify.Coverage.TensorComposites.Positional
import TorchLean.Verify.Coverage.TensorComposites.Routing
import TorchLean.Verify.Coverage.TensorComposites.Softmax
import TorchLean.Verify.Coverage.TensorOperations.Movement
import TorchLean.Verify.Coverage.TensorOperations.Reduction
import TorchLean.Verify.Coverage.TensorOperations.Window
import TorchLean.Verify.Coverage.Training

/-!
# Facts of the registered operators read off the definitions

`facts c` reads facts of the constructor `c` of `TorchLean.Op` off the library's definitions while
a file is elaborated. The guide's operator tables (`TorchLeanBlueprint.OpTable`) render them as
cells:

* the capabilities of the scalar that `Op.rule?` reads for the rule (`Op.need`), and the attributes
  at which the operator has a rule (`Op.isRuleAdmissible`);
* whether the LibTorch table has an entry for the operator (`TorchLean.LibTorch.OpKernel.ofOp`);
* which inputs are value inputs, the certificates registered for the operator
  (`TorchLean.Op.certificates`) with the fields of the rule each one reads, and whether the rule has
  a forward mode (`Rule.jvp?`);
* which bound propagations have an arm for the operator: the certificate checker
  (`TorchLean.CROWN.Op.cert?`), interval propagation (`TorchLean.CROWN.Op.ibp?`) and the backward
  sweep of CROWN (`TorchLean.CROWN.Op.backwardRule`).

`extras c` reads what only the catalog reports: whether the generated CUDA table has an entry
(`TorchLean.LibTorch.OpKernel.generated`), and where the rule has an alias rule for two inputs that
are one node (`Rule.alias?`), a backward that is a surrogate and not the derivative of the forward
(`Rule.surrogate`), and a forward that computes on the numbers its inputs stand for
(`Rule.numerical`).

A fact is computed by reducing the definition at the constructor applied to fresh attributes, with
every element attribute at the model's scalar. A match on an attribute splits the attribute into
its constructors, so a fact says whether a property holds at every attribute, at none or at some
(`Extent`). Where the input ports depend on an attribute, so that their list, a port or the sort of
a port does not reduce, the attribute is split the same way before any definition is reduced, and
an input is a value input where it is one for some constructor. A list attribute that the ports are
computed from has two entries instead, and a natural number its least value the hypotheses allow,
so the facts of such an operator describe that instance. A bound propagation has an arm for an
operator when its definition returns a result at some attributes and inputs. A definition that
does not reduce to a decided fact is an error that names the operator.
-/

namespace TorchLeanBlueprint.OpFacts

open Lean Meta

/-- What a reduction ends at: a constructor, an input, a declaration it stops at, or a term it is
stuck on, with the reason. -/
inductive Leaf where
  | ctor (name : Name)
  | data
  | stop (name : Name)
  | unknown (why : String)
  deriving Inhabited, BEq

/-- The leaf, as a phrase of an error message. -/
def Leaf.text : Leaf → String
  | .ctor n => s!"the constructor {n}"
  | .data => "an input"
  | .stop n => s!"a call of {n}"
  | .unknown why => why

/-- A reduction: a result, a split over the values of an attribute, where every child is a region
of the attributes, or a split over the inputs, where the children are alternatives. -/
inductive Tree where
  | leaf (l : Leaf)
  | attr (children : Array Tree)
  | data (children : Array Tree)
  deriving Inhabited

/-- The leaves of a reduction. -/
partial def Tree.leaves : Tree → Array Leaf
  | .leaf l => #[l]
  | .attr cs | .data cs => cs.foldl (· ++ ·.leaves) #[]

/-- Where a property of the result holds: at every attribute, at none, at some. -/
inductive Cover where
  | every
  | never
  | some
  | vacuous
  | unknown (why : String)
  deriving Inhabited, BEq

/-- The cover, as a phrase of an error message. -/
def Cover.text : Cover → String
  | .every => "at every attribute"
  | .never => "at no attribute"
  | .some => "at some attributes"
  | .vacuous => "at no attribute its hypotheses allow"
  | .unknown why => why

/-- Some input has the property: an input split holds where one of its children holds. -/
partial def Tree.cover (pos : Leaf → Option Bool) : Tree → Cover
  | .leaf l =>
    match pos l with
    | Option.some true => .every
    | Option.some false => .never
    | none => .unknown l.text
  | .attr cs =>
    let rs := (cs.map (·.cover pos)).filter (· != .vacuous)
    if rs.isEmpty then .vacuous else
    if rs.contains .some || rs.contains .every && rs.contains .never then .some
    else match rs.find? (· matches .unknown _) with
      | Option.some u => u
      | none => if rs.all (· == .never) then .never else .every
  | .data cs =>
    let rs := (cs.map (·.cover pos)).filter (· != .vacuous)
    if rs.isEmpty then .vacuous else
    if rs.contains .every then .every
    else if rs.all (· == .never) then .never
    else if (rs.filter (· == .some)).size == 1 && rs.all (fun r => r == .some || r == .never) then
      .some
    else match rs.find? (· matches .unknown _) with
      | Option.some u => u
      | none => .unknown "two inputs at some attributes"

/-- Some leaf has the property: a leaf where it holds, every leaf where it fails, or unknown. -/
partial def Tree.reach (pos : Leaf → Option Bool) : Tree → Cover
  | .leaf l =>
    match pos l with
    | Option.some true => .every
    | Option.some false => .never
    | none => .unknown l.text
  | .attr cs | .data cs =>
    let rs := cs.map (·.reach pos)
    if rs.contains .every then .every
    else match rs.find? (· matches .unknown _) with
      | Option.some u => u
      | none => if rs.isEmpty then .vacuous else .never

/-- The context of a reduction. -/
structure Ctx where
  /-- The inputs: the references of a node and the fields of a split over inputs. -/
  data : FVarIdSet
  /-- The declarations the reduction stops at. -/
  stops : NameSet := {}
  /-- The property whose cover is wanted: the exploration stops where the cover is decided. -/
  pos : Option (Leaf → Option Bool) := none
  /-- The heartbeats the exploration may use. -/
  budget : Nat := 20000000
  /-- The heartbeats at the start of the exploration. -/
  start : Nat := 0
  /-- What the attributes satisfy: the propositions among them, and `0 < n` for one in `Fin n`. -/
  facts : Array Expr := #[]
  /-- Whether the property is wanted at some attributes and some inputs rather than at every
  attribute for some input. -/
  reach : Bool := false

/-- The counters of a reduction, and the depth of each attribute a split introduced. -/
structure St where
  fuel : Nat := 50000
  leaves : Nat := 0
  depth : FVarIdMap Nat := {}

abbrev M := ReaderT Ctx (StateRefT St MetaM)

/-- What a term is stuck on: an input, an attribute, or neither, with the reason. -/
inductive Reason where
  | data
  | attr (x : FVarId)
  | none (why : String)

/-- The loops the explorer keeps folded and reads by their bodies. -/
def loops : NameSet := NameSet.empty |>.insert ``Vector.ofFnM |>.insert ``Array.ofFnM

/-- One delta step at the head of `e`: `unfoldDefinition?`, and otherwise the definition's value,
for the matchers and the recursive definitions whose smart unfolding is stuck. -/
def delta? (e : Expr) : MetaM (Option Expr) := do
  if let some e' ← unfoldDefinition? e then return some e'
  let .const name us := e.getAppFn | return none
  if loops.contains name then return none
  let some info@(.defnInfo _) := (← getEnv).find? name | return none
  return some ((← instantiateValueLevelParams info us).betaRev e.getAppRevArgs)

/-- `whnf`, with a matcher it leaves stuck at its restricted transparency unfolded and reduced
again, and a cast along an equation whose sides do not reduce read as its value. -/
partial def whnfM (e : Expr) (fuel : Nat := 16) : MetaM Expr := do
  let e ← whnf e
  if fuel == 0 then return e
  let .const name _ := e.getAppFn | return e
  if let some (.recInfo r) := (← getEnv).find? name then
    let args := e.getAppArgs
    if r.k && r.numMinors == 1 && args.size > r.getMajorIdx then
      if let some minor := args[r.numParams + r.numMotives]? then
        return ← whnfM (mkAppN minor args[r.getMajorIdx + 1:]) (fuel - 1)
    return e
  unless ← isMatcher name do return e
  let some e' ← delta? e | return e
  whnfM e' (fuel - 1)

/-- What the reduction of `e` is stuck on. -/
partial def reason (e : Expr) (fuel : Nat := 256) : M Reason := do
  if fuel == 0 then return .none "reason fuel"
  let e ← whnfCore e
  match e.getAppFn with
  | .fvar x => return if (← read).data.contains x then .data else .attr x
  | .proj _ i b =>
    let b ← whnfM b
    if let some field ← projectCore? b i then
      return ← reason (mkAppN field e.getAppArgs) (fuel - 1)
    reason b (fuel - 1)
  | .const name _ =>
    match (← getEnv).find? name with
    | some (.recInfo r) =>
      let args := e.getAppArgs
      -- a cast along an equation whose sides do not reduce: its value
      if r.k && r.numMinors == 1 then
        if let some minor := args[r.numParams + r.numMotives]? then
          return ← reason (mkAppN minor args[r.getMajorIdx + 1:]) (fuel - 1)
      match args[r.getMajorIdx]? with
      | some major =>
        match ← whnfM major with
        | .lit (.natVal n) =>
          -- a numeral major: the recursor at the constructor it stands for
          let c := if n == 0 then mkConst ``Nat.zero
            else mkApp (mkConst ``Nat.succ) (mkRawNatLit (n - 1))
          reason (mkAppN e.getAppFn (args.set! r.getMajorIdx c)) (fuel - 1)
        | major => reason major (fuel - 1)
      | none => return .none s!"a partial application of {name}"
    | some (.ctorInfo _) => return .none s!"the constructor {name}"
    | _ =>
      match ← delta? e with
      | some e' => reason e' (fuel - 1)
      | none => return .none s!"the constant {name}"
  | .mvar _ => return .none "a metavariable"
  | f => return .none s!"a term of kind {f.ctorName}"

/-- The fact an attribute `x` gives: its type if it is a proposition, `0 < n` if it is in
`Fin n`. -/
def factOf (x : Expr) : MetaM (Option Expr) := do
  let type := (← inferType x).cleanupAnnotations
  if ← isProp type then return some type
  let type ← whnf type
  if type.isAppOfArity ``Fin 1 then
    return some (← mkAppM ``LT.lt #[mkNatLit 0, type.appArg!])
  return none

/-- `p` reduces to false. -/
def refuted (p : Expr) : MetaM Bool := do
  try
    let inst ← synthInstance (mkApp (mkConst ``Decidable) p)
    return (← whnf (mkApp2 (mkConst ``Decidable.decide) p inst)).isConstOf ``Bool.false
  catch _ => return false

/-- The inductive type of an attribute a split may enumerate: no indices, and not recursive except
`List` and `Nat`. -/
def splittable (type : Expr) : MetaM (Option (InductiveVal × List Level × Array Expr)) := do
  if ← isProp type then return none
  let type ← whnf type
  let .const name us := type.getAppFn | return none
  let some (.inductInfo info) := (← getEnv).find? name | return none
  if info.numIndices != 0 || info.isUnsafe then return none
  if info.isRec && !(name == ``List || name == ``Nat) then return none
  return some (info, us, type.getAppArgs)

/-- `k` at each constructor of the attribute `x`, applied to fresh attributes, three deep. -/
partial def split (x : FVarId) (e : Expr) (k : Expr → M Tree) : M (Option Tree) := do
  let some (info, us, params) ← splittable (← inferType (.fvar x)) | return none
  let d := ((← get).depth.get? x).getD 0
  if d ≥ 3 then return none
  let mut out := #[]
  for c in info.ctors do
    let ctor := mkAppN (mkConst c us) params
    let rest ← instantiateForall (← inferType (mkConst c us)) params
    let t? ← forallTelescope rest fun fields _ => do
      let value := mkAppN ctor fields
      let facts := ((← read).facts.map (·.replaceFVar (.fvar x) value)) ++
        (← fields.filterMapM (fun f => (factOf f : MetaM (Option Expr))))
      if ← facts.anyM (fun f => (refuted f : MetaM Bool)) then return none
      modify fun s =>
        { s with depth := fields.foldl (fun m f => m.insert f.fvarId! (d + 1)) s.depth }
      withReader ({ · with facts }) do
        return some (← k (e.replaceFVar (.fvar x) value))
    let some t := t? | continue
    out := out.push t
    if let some p := (← read).pos then
      if (← read).reach then
        if (Tree.attr out).reach p == .every then break
      else if (Tree.attr out).cover p == .some then break
  return some (.attr out)

/-- An option is some. -/
def posSome : Leaf → Option Bool
  | .ctor n =>
    if n == ``Option.some then some true else if n == ``Option.none then some false else none
  | .data => some true
  | _ => none

/-- A term `m` stuck on an input, or in a search for some value a decision on inputs, at each
constructor of its type with inputs as the fields, and `k` at `rebuild` of each. -/
def dataSplit? (m : Expr) (rebuild : Expr → Expr) (k : Expr → M Tree) : M (Option Tree) := do
  let type ← whnf (← inferType m)
  unless (← read).reach && m.hasAnyFVar (← read).data.contains &&
      (type.isConstOf ``Bool || type.isAppOf ``Decidable) do
    let .data ← reason m | return none
  let .const tname us := type.getAppFn | return none
  let some (.inductInfo info) := (← getEnv).find? tname | return none
  if info.isRec || info.numIndices != 0 then return none
  let params := type.getAppArgs
  let mut out := #[]
  for c in info.ctors do
    let rest ← instantiateForall (← inferType (mkConst c us)) params
    let t ← forallTelescope rest fun fields _ =>
      withReader (fun ctx => { ctx with data := fields.foldl (·.insert ·.fvarId!) ctx.data }) do
        k (rebuild (mkAppN (mkAppN (mkConst c us) params) fields))
    out := out.push t
    if let some p := (← read).pos then
      if (← read).reach then
        if (Tree.data out).reach p == .every then break
      else if (Tree.data out).cover p == .every then break
  return some (.data out)

/-- In a search for some value, a fold over a list that does not reduce to a constructor, or over
`List.finRange n` for a length `n` with attributes in it: its initial value, or its step at an input
accumulator and an input element. -/
def foldl? (e : Expr) (rebuild : Expr → Expr) (k : Expr → M Tree) : M (Option Tree) := do
  unless (← read).reach && e.isAppOfArity ``List.foldl 5 do return none
  let args := e.getAppArgs
  let open_ := args[4]!.isAppOfArity ``List.finRange 1 && args[4]!.appArg!.hasFVar
  unless open_ do
    let l ← whnfM args[4]!
    if l.isAppOf ``List.nil || l.isAppOf ``List.cons then return none
  let first ← k (rebuild args[3]!)
  if let some p := (← read).pos then
    if first.reach p == .every then return some (.data #[first])
  let step ← withLocalDeclD `acc args[0]! fun acc => withLocalDeclD `x args[1]! fun x =>
    withReader (fun ctx => { ctx with data := (ctx.data.insert acc.fvarId!).insert x.fvarId! }) do
      k (rebuild (mkApp2 args[2]! acc x))
  return some (.data #[first, step])

mutual

/-- The reduction of `e` followed to the term it is stuck on, rewritten there, and `k` at `rebuild`
of the result: a major premise or a structure `whnfM` reduces to a constructor is that constructor,
a cast is its value, a comparison `Nat.beq a b`, `Nat.ble a b` or `List.beq a b` (for an equality
that decides `=`) of definitionally equal sides is true, and a loop in `Option` whose body is some
at every index is some of a fresh input. -/
partial def unstick? (e : Expr) (rebuild : Expr → Expr) (k : Expr → M Tree) (fuel : Nat := 256) :
    M (Option Tree) := do
  if fuel == 0 then return none
  let e ← whnfCore e
  let f := e.getAppFn
  let args := e.getAppArgs
  match f with
  | .proj s i b =>
    let b ← whnfM b
    if let some field ← projectCore? b i then return some (← k (rebuild (mkAppN field args)))
    unstick? b (fun b' => rebuild (mkAppN (.proj s i b') args)) k (fuel - 1)
  | .const name _ =>
    if let some t ← foldl? e rebuild k then return some t
    if (name == ``Nat.beq || name == ``Nat.ble) && args.size == 2 then
      if ← isDefEq args[0]! args[1]! then return some (← k (rebuild (mkConst ``Bool.true)))
    -- lists compared by an equality that decides `=`
    if name == ``List.beq && args.size == 4 && args[1]!.isAppOf ``instBEqOfDecidableEq then
      if ← isDefEq args[2]! args[3]! then return some (← k (rebuild (mkConst ``Bool.true)))
    if loops.contains name then
      unless args.size ≥ 2 && (← whnf args[0]!).isConstOf ``Option do return none
      let body := args.back!
      let .forallE _ dom _ _ ← whnf (← inferType body) | return none
      let t ← withLocalDeclD `j dom fun j => do
        let facts := (← read).facts ++ (← (factOf j : MetaM (Option Expr))).toArray
        if ← facts.anyM (fun f => (refuted f : MetaM Bool)) then return Tree.attr #[]
        withReader ({ · with facts, pos := some posSome }) (explore (mkApp body j))
      let type ← whnf (← inferType e)
      let some u := type.getAppFn.constLevels!.head? | return none
      let value := type.appArg!
      let c := if (← read).reach then t.reach posSome else t.cover posSome
      if (← read).reach && c == .never then
        return some (.attr #[← k (rebuild (mkApp (mkConst ``Option.none [u]) value))])
      unless c == .every || c == .vacuous do
        return some (.leaf (.unknown s!"the body of a loop {name} is some {c.text}"))
      return ← withLocalDeclD `loop value fun v =>
        withReader (fun ctx => { ctx with data := ctx.data.insert v.fvarId! }) do
          return some (.attr #[← k (rebuild (mkApp2 (mkConst ``Option.some [u]) value v))])
    match (← getEnv).find? name with
    | some (.recInfo r) =>
      if r.k && r.numMinors == 1 && args.size > r.getMajorIdx then
        if let some minor := args[r.numParams + r.numMotives]? then
          return some (← k (rebuild (mkAppN minor args[r.getMajorIdx + 1:])))
      let some major := args[r.getMajorIdx]? | return none
      let m ← whnfM major
      let reduced := mkAppN f (args.set! r.getMajorIdx m)
      if m.isRawNatLit then return some (← k (rebuild reduced))
      if let .const mc _ := m.getAppFn then
        if let some (.ctorInfo _) := (← getEnv).find? mc then return some (← k (rebuild reduced))
      let rebuild' := fun m => rebuild (mkAppN f (args.set! r.getMajorIdx m))
      if let some t ← unstick? m rebuild' k (fuel - 1) then return some t
      dataSplit? m rebuild' k
    | some (.ctorInfo _) => return none
    | _ =>
      let some e' ← delta? e | return none
      unstick? e' rebuild k (fuel - 1)
  | _ => return none

/-- The reduction tree of `e`. -/
partial def explore (e : Expr) : M Tree := do
  let s ← get
  let leaf (l : Leaf) : M Tree := do
    modify fun s => { s with leaves := s.leaves + 1 }
    return .leaf l
  if s.fuel == 0 then return ← leaf (.unknown "the exploration ran out of fuel")
  if (← IO.getNumHeartbeats) - (← read).start > (← read).budget then
    return ← leaf (.unknown "the exploration ran out of heartbeats")
  if s.leaves ≥ 512 then return ← leaf (.unknown "the exploration reached 512 leaves")
  set { s with fuel := s.fuel - 1 }
  let e ← whnfCore e
  -- `e` at each constructor of its major premise `m`, the argument `idx`. The fresh fields are
  -- inputs when `m` is stuck on an input
  let branch (idx : Nat) (m : Expr) (input : Bool) (fallback : Leaf) : M Tree := do
    let type ← whnf (← inferType m)
    let .const tname us := type.getAppFn | leaf fallback
    let some (.inductInfo info) := (← getEnv).find? tname | leaf fallback
    if info.isRec || info.numIndices != 0 then return ← leaf fallback
    let params := type.getAppArgs
    let f := e.getAppFn
    let args := e.getAppArgs
    let mut out := #[]
    for c in info.ctors do
      let ctor := mkAppN (mkConst c us) params
      let rest ← instantiateForall (← inferType (mkConst c us)) params
      let t ← forallTelescope rest fun fields _ =>
        let inputs (ctx : Ctx) : Ctx :=
          if input then { ctx with data := fields.foldl (·.insert ·.fvarId!) ctx.data } else ctx
        withReader inputs do
          explore (mkAppN f (args.set! idx (mkAppN ctor fields)))
      out := out.push t
      if let some p := (← read).pos then
        if (← read).reach then
          if (Tree.data out).reach p == .every then break
        else
          if input && (Tree.data out).cover p == .every then break
          if !input && (Tree.attr out).cover p == .some then break
    return if input then .data out else .attr out
  match e.getAppFn with
  | .fvar x => leaf (if (← read).data.contains x then .data else .unknown "an attribute")
  | .lit _ => leaf (.ctor `literal)
  | .lam .. => leaf (.ctor `function)
  | .proj _ i b =>
    let b ← whnfM b
    if let some field ← projectCore? b i then return ← explore (mkAppN field e.getAppArgs)
    match ← reason b with
    | .data => leaf .data
    | .attr x =>
      match ← split x e explore with
      | some t => return t
      | none => leaf (.unknown s!"a projection of the attribute {(← x.getDecl).userName}")
    | .none why => leaf (.unknown s!"a projection of {why}")
  | .const name _ =>
    if (← read).stops.contains name then return ← leaf (.stop name)
    if let some t ← foldl? e id explore then return t
    match (← getEnv).find? name with
    | some (.ctorInfo _) => leaf (.ctor name)
    | some (.recInfo r) =>
      let idx := r.getMajorIdx
      let args := e.getAppArgs
      match args[idx]? with
      | none => leaf (.unknown s!"a partial application of {name}")
      | some major =>
        let m ← whnfM major
        if let .const mc _ := m.getAppFn then
          if let some (.ctorInfo _) := (← getEnv).find? mc then
            return ← explore (mkAppN e.getAppFn (args.set! idx m))
        if m.isRawNatLit then
          return ← explore (mkAppN e.getAppFn (args.set! idx m))
        -- in a search for some value, a decision on inputs takes either value
        if (← read).reach && m.hasAnyFVar (← read).data.contains then
          let type ← whnf (← inferType m)
          if type.isConstOf ``Bool || type.isAppOf ``Decidable then
            return ← branch idx m true .data
        if let some t ← unstick? m (fun m' => mkAppN e.getAppFn (args.set! idx m')) explore then
          return t
        -- a cast along an equation whose sides do not reduce: its value
        if r.k && r.numMinors == 1 then
          if let some minor := args[r.numParams + r.numMotives]? then
            return ← explore (mkAppN minor args[idx + 1:])
        match ← reason m with
        | .data => branch idx m true .data
        | .attr x =>
          if let some t ← split x e explore then return t
          branch idx m false (.unknown s!"{name} on the attribute {(← x.getDecl).userName}")
        | .none why => leaf (.unknown s!"{name} on {why}")
    | _ =>
      match ← delta? e with
      | some e' => explore e'
      | none => leaf (.unknown s!"the constant {name}")
  | f => leaf (.unknown s!"a term of kind {f.ctorName}")

end

/-- The facts of the attributes of the operator `op`. -/
def factsOf (op : Expr) : MetaM (Array Expr) :=
  op.getAppArgs.filterMapM fun x => if x.isFVar then factOf x else pure none

/-- The reduction tree of `e`, with the free variables `data` as inputs. -/
def run (data : Array Expr) (e : Expr) (stops : NameSet := {})
    (pos : Option (Leaf → Option Bool) := none) (facts : Array Expr := #[]) (reach := false) :
    MetaM Tree := do
  let ctx : Ctx := { data := data.foldl (fun s x => s.insert x.fvarId!) {}, stops, pos,
                     start := ← IO.getNumHeartbeats, facts, reach }
  -- the loops stay folded, but the arithmetic of `Nat` unfolds, its division by zero included
  withCanUnfoldPred (fun cfg info =>
      if loops.contains info.name then pure false
      else if info.name.getPrefix == `Nat then pure true else canUnfoldDefault cfg info) do
    (explore e |>.run ctx).run' {}

/-- The entries of a list of ports, after reducing it to its constructors. -/
partial def portList (l : Expr) : MetaM (Option (Array Expr)) := do
  let l ← whnf l
  if l.isAppOfArity ``List.nil 1 then return some #[]
  if l.isAppOfArity ``List.cons 3 then
    let some rest ← portList l.appArg! | return none
    return some (#[l.appFn!.appArg!] ++ rest)
  return none

/-- The input and output ports of the operator `op`. -/
def portsOf (op : Expr) : MetaM (Expr × Expr) := do
  let ty ← whnfR (← inferType op)
  let #[ins, outs] := ty.getAppArgs | throwError "not an operator: {ty}"
  return (ins, outs)

/-- The attribute the input ports `ins` are stuck on: the free variable at which the list, a port,
its sort or the role of a scalar port stops reducing, if that is an attribute. -/
partial def portsStuckOn (ins : Expr) : MetaM (Option Expr) := do
  let l ← whnf ins
  if l.isAppOfArity ``List.nil 1 then return none
  unless l.isAppOfArity ``List.cons 3 do return ← attr l
  let p ← whnf l.appFn!.appArg!
  unless p.isAppOfArity ``TorchLean.Port.mk 2 do return ← attr p
  let kind ← TorchLean.Port.whnfKind p.appFn!.appArg!
  unless ← isConstructorApp kind do return ← attr kind
  if kind.isAppOfArity ``TorchLean.Port.Kind.scalar 1 then
    unless ← isConstructorApp kind.appArg! do return ← attr kind.appArg!
  portsStuckOn l.appArg!
where
  /-- The attribute `e` is stuck on. -/
  attr (e : Expr) : MetaM (Option Expr) := do
    match ← (reason e |>.run { data := {} }).run' {} with
    | .attr x => return some (.fvar x)
    | _ => return none

/-- `k` at `op` with its attribute `x`, one of `xs`, set to the value `v`, whose fields are the
fresh attributes `fields`: the attributes after `x` are made fresh at their types at `v`, and `k`
receives the attributes of the result. -/
def withAttr (xs : Array Expr) (x v : Expr) (fields : Array Expr) (op : Expr)
    (k : Array Expr → Expr → MetaM α) : MetaM α := do
  let some i := xs.idxOf? x | k (xs ++ fields) (op.replaceFVar x v)
  let later := xs.extract (i + 1) xs.size
  let body := (← mkLambdaFVars later op).replaceFVar x v
  lambdaBoundedTelescope body later.size fun ys op' => k (xs.extract 0 i ++ fields ++ ys) op'

/-- `k` at each instance of the operator `op` of `c`, whose attributes are `xs`, at which the input
ports reduce to a list of ports of decided sorts: `op` itself where they do, and otherwise the
instances at each constructor of the attribute they are stuck on, its fields fresh attributes, for
an attribute of an inductive type without indices or recursion, and at the least value its
hypotheses allow for a natural number. -/
partial def instances (c : Name) (xs : Array Expr) (op : Expr) (k : Expr → MetaM α)
    (fuel : Nat := 8) (fixed : Option (IO.Ref (Array String)) := none) : MetaM (Array α) := do
  let (ins, _) ← portsOf op
  let some x ← portsStuckOn ins | return #[← k op]
  let why := m!"the input ports of {c} are stuck on the attribute {(← x.fvarId!.getDecl).userName}"
  if fuel == 0 then throwError why
  let refutes (facts : Array Expr) : MetaM Bool := facts.anyM fun f => refuted f
  let type ← whnf (← inferType x)
  if type.isConstOf ``Nat then
    for n in [0:16] do
      let found ← withAttr xs x (mkNatLit n) #[] op fun xs' op' => do
        if ← refutes (← factsOf op') then return none
        return some (← instances c xs' op' k (fuel - 1) fixed)
      if let some r := found then
        if let some ref := fixed then
          ref.modify (·.push s!"{(← x.fvarId!.getDecl).userName} := {n}")
        return r
    throwError why
  let some (info, us, params) ← splittable type | throwError why
  if info.isRec then throwError why
  let mut out := #[]
  for ctor in info.ctors do
    let rest ← instantiateForall (← inferType (mkConst ctor us)) params
    let found ← forallTelescope rest fun fields _ => do
      let value := mkAppN (mkAppN (mkConst ctor us) params) fields
      withAttr xs x value fields op fun xs' op' => do
        if ← refutes ((← factsOf op') ++ (← fields.filterMapM factOf)) then return #[]
        instances c xs' op' k (fuel - 1) fixed
    out := out ++ found
  return out

/-- `k` at each instance of the constructor `c` applied to fresh attributes. With `scalar`, each
element attribute is the scalar, reduction orders are left folds, list attributes used to compute
the input ports have two entries where needed, and an attribute the input ports are still stuck on
gives an instance at each of its constructors, or at its least value for a natural number
(`instances`). The attributes fixed this way, other than by a split into constructors, are pushed to
`fixed`, as `n := 1`. -/
def withOp (c : Name) (scalar : Bool) (k : Expr → MetaM α)
    (fixed : Option (IO.Ref (Array String)) := none) : MetaM (Array α) := do
  let info ← getConstInfoCtor c
  forallTelescope info.type fun xs _ => do
    let mut op := mkAppN (mkConst c (info.levelParams.map fun _ => Level.zero)) xs
    unless scalar do return #[← k op]
    let note (x : Expr) (value : String) : MetaM Unit := do
      if let some ref := fixed then
        ref.modify (·.push s!"{(← x.fvarId!.getDecl).userName} := {value}")
    for x in xs do
      let t := (← inferType x).cleanupAnnotations
      if t.isConstOf ``TorchLean.Op.Element then
        op := op.replaceFVar x (mkConst ``TorchLean.Op.Element.scalar)
        note x ".scalar"
      else if t.isConstOf ``TorchLean.Op.NumericElement then
        op := op.replaceFVar x (mkConst ``TorchLean.Op.NumericElement.scalar)
        note x ".scalar"
      else if t.isConstOf ``TorchLean.Tensor.ReduceOrder then
        op := op.replaceFVar x (mkConst ``TorchLean.Tensor.ReduceOrder.leftFold)
        note x ".leftFold"
    let (ins, _) ← portsOf op
    if (← portList ins).isSome then return ← instances c xs op k (fixed := fixed)
    for x in xs do
      let t ← whnf (← inferType x)
      if t.isAppOfArity ``List 1 then
        let elem := t.appArg!
        let found ← withLocalDeclD `a elem fun a => withLocalDeclD `b elem fun b => do
          let op' := op.replaceFVar x (← mkListLit elem [a, b])
          let (ins', _) ← portsOf op'
          unless (← portList ins').isSome do return none
          return some (← instances c (xs ++ #[a, b]) op' k (fixed := fixed))
        if let some r := found then
          note x "[a, b]"
          return r
    instances c xs op k (fixed := fixed)

/-- Which input ports of `op` hold values, the ports a gradient flows into. -/
def valueInputs (op : Expr) : MetaM (Option (Array Bool)) := do
  let (ins, _) ← portsOf op
  let some ports ← portList ins | return none
  ports.mapM fun p => do
    let p ← whnf p
    if p.isAppOfArity ``TorchLean.Port.mk 2 then
      return TorchLean.Port.isScalarAt
        (← TorchLean.Port.whnfKind p.appFn!.appArg!) ``TorchLean.Port.Role.value
    return false

/-- The number of binders of `t` before the first one of type `n`. -/
def countBefore (t : Expr) (n : Name) : Nat := go t 0 where
  go : Expr → Nat → Nat
    | .forallE _ d b _, k => if d.isConstOf n then k else go b (k + 1)
    | _, k => k

/-- The operator `op` packed with its ports, as a graph node holds it. -/
def operatorOf (op : Expr) : MetaM Expr := do
  let ty ← whnfR (← inferType op)
  let #[ins, outs] := ty.getAppArgs | throwError "not an operator: {ty}"
  let ports ← inferType ins
  let opC := ty.getAppFn
  let u := Level.zero
  let inner := mkApp4 (mkConst ``Sigma.mk [u, u]) ports
    (.lam `outs ports (mkApp2 opC ins (.bvar 0)) .default) outs op
  let outer := Expr.lam `ins ports (mkApp2 (mkConst ``Sigma [u, u]) ports
    (.lam `outs ports (mkApp2 opC (.bvar 1) (.bvar 0)) .default)) .default
  return mkApp4 (mkConst ``Sigma.mk [u, u]) ports outer ins inner

/-- The reduction tree of the bound propagation `fn` at a node of `op` on fresh references, with
its other arguments fresh and the references as inputs. -/
def boundLeaves (fn : Name) (op : Expr) (nIns : Nat) (stops : NameSet := {})
    (pos : Option (Leaf → Option Bool) := none) (reach := true) : MetaM Tree := do
  let info ← getConstInfo fn
  let c := mkConst fn (info.levelParams.map fun _ => Level.zero)
  let n := countBefore info.type ``TorchLean.IR.Operator
  forallBoundedTelescope info.type (some n) fun xs _ => do
    let refTy := mkConst ``TorchLean.IR.Ref
    withLocalDeclsD ((List.range nIns).toArray.map fun i =>
        (Name.mkSimple s!"r{i}", fun _ => pure refTy)) fun rs => do
      let sigma ← operatorOf op
      let e := mkAppN c (xs ++ #[sigma, ← mkListLit refTy rs.toList])
      run (xs ++ rs) e stops pos (← factsOf op) reach

/-- The reduction tree of `flag r`, a Boolean, at the rule `r` of `op` where there is one and of
`false` where there is none, at a capability record that holds every capability. -/
def ruleLeaves (op : Expr) (flag : Expr → MetaM Expr) (pos : Option (Leaf → Option Bool) := none) :
    MetaM Tree := do
  let info ← getConstInfo ``TorchLean.Op.rule?
  let spec := mkConst ``TorchLean.Op.rule? (info.levelParams.map fun _ => Level.zero)
  let rec count : Expr → Nat → Nat
    | .forallE _ d b _, k => if d.isAppOf ``TorchLean.Op.Capabilities then k else count b (k + 1)
    | _, k => k
  forallBoundedTelescope info.type (some (count info.type 0)) fun xs _ => do
    let α := xs[0]!
    let mkTy ← instantiateForall (← inferType (mkConst ``TorchLean.Op.Capabilities.mk)) #[α]
    let fieldTys ← forallTelescope mkTy fun fs _ => fs.mapM fun f => do
      return (← inferType f).appArg!
    withLocalDeclsD (fieldTys.map fun t => (`c, fun _ => pure t)) fun cs => do
      let caps := mkAppN (mkApp (mkConst ``TorchLean.Op.Capabilities.mk) α)
        ((cs.zip fieldTys).map fun (c, t) => mkApp2 (mkConst ``Option.some [Level.zero]) t c)
      let (ins, outs) ← portsOf op
      let app := mkAppN spec (xs ++ #[caps, ins, outs, op])
      let ruleTy := (← inferType app).appArg!
      let has ← withLocalDeclD `r ruleTy fun r => do mkLambdaFVars #[r] (← flag r)
      run (xs ++ cs) (← mkAppM ``Option.any #[has, app]) {} pos (← factsOf op)

/-- The reduction tree of whether the rule of `op` has a forward mode (`ruleLeaves`). -/
def jvpLeaves (op : Expr) (pos : Option (Leaf → Option Bool) := none) : MetaM Tree :=
  ruleLeaves op (fun r => do mkAppM ``Option.isSome #[← mkAppM ``TorchLean.Op.Rule.jvp? #[r]]) pos

/-- The fields of a rule a statement reads. -/
structure RuleFields where
  forward : Bool
  backward : Bool
  prepare : Bool
  jvp : Bool

/-- The fields of `TorchLean.Op.Rule` that `type` reads. -/
def ruleFields (type : Expr) : MetaM RuleFields := do
  let fields := getStructureFields (← getEnv) ``TorchLean.Op.Rule
  let reads (field : Name) : Bool :=
    (type.find? fun e => e.isAppOf (``TorchLean.Op.Rule ++ field) ||
      match e with
      | .proj owner position _ => owner == ``TorchLean.Op.Rule && fields[position]? == some field
      | _ => false).isSome
  return { forward := reads `forward, backward := reads `backward, prepare := reads `prepare,
           jvp := reads `jvp? }

/-- The declarations at which the backward sweep of CROWN leaves an operator without an arm: it
discharges the coefficient against the box, or it ends. -/
def crownStops : NameSet :=
  ({} : NameSet).insert ``TorchLean.CROWN.Op.consumeAt
    |>.insert ``TorchLean.CROWN.Directed.State.fail

/-- A Boolean is true. -/
def posBool (l : Leaf) : Option Bool :=
  if l == .ctor ``Bool.true then some true else if l == .ctor ``Bool.false then some false else none

/-- An option is some. -/
def posOpt (l : Leaf) : Option Bool :=
  if l == .ctor ``Option.some then some true else if l == .ctor ``Option.none then some false
  else none

/-- A box is found: some, or a box read from the inputs. -/
def posBox (l : Leaf) : Option Bool := if l == .data then some true else posOpt l

/-- The backward sweep passes the coefficient on through an arm of its own. -/
def posOwn (l : Leaf) : Option Bool :=
  if l == .ctor ``TorchLean.CROWN.Directed.State.mk then some true
  else if l matches .stop _ then some false else none

/-- The class of the scalar that holds each capability an operator can need. -/
def needClasses : List (Name × String) :=
  [(``TorchLean.Op.Need.rounding, "Rounding"), (``TorchLean.Op.Need.erf, "Erf"),
   (``TorchLean.Op.Need.inverseTrig, "InverseTrig"),
   (``TorchLean.Op.Need.cbrt, "Cbrt"), (``TorchLean.Op.Need.nextafter, "NextAfter"),
   (``TorchLean.Op.Need.bits, "Bits"), (``TorchLean.Op.Need.special, "Special"),
   (``TorchLean.Op.Need.frexp, "Frexp"), (``TorchLean.Op.Need.fma, "FMA"),
   (``TorchLean.Op.Need.complex, "ComplexFunctions")]

/-- The certificates registered for `c`, with the fields of the rule each one reads. An `enclosure`
certificate reads the forward map, a `forward` certificate is an equation about an application of
the operator and need read no field, and every other one reads the pullback, the prepared state or
the forward mode. -/
def certsOf (c : Name) : MetaM (Array (TorchLean.Op.CertEntry × RuleFields)) := do
  (TorchLean.Op.certificates (← getEnv) c).mapM fun entry => do
    let fields ← ruleFields (← getConstInfo entry.certificate).type
    if entry.kind == `enclosure then
      unless fields.forward do
        throwError "the certificate {entry.certificate} of {c} reads no forward map of the rule"
    else if entry.kind == `forward then
      pure ()
    else unless fields.backward || fields.prepare || fields.jvp do
      throwError "the certificate {entry.certificate} of {c} reads no gradient of the rule"
    return (entry, fields)

/-- Compute the checker route even when the test in `cert?` is stuck on attributes.
If the backend transfer is absent and the shared transfer gives no box, both branches fail. -/
def checkerLeaves (op : Expr) (n : Nat) : MetaM Tree := do
  let cert ← boundLeaves ``TorchLean.CROWN.Op.cert? op n {} posBox
  if let .unknown _ := cert.reach posBox then
    let backend ← whnf (mkApp (mkConst ``TorchLean.CROWN.Op.backendTransfer) (← operatorOf op))
    if backend.isAppOf ``Option.none then
      let shared ← boundLeaves ``TorchLean.CROWN.Op.shared? op n {} posBox
      if shared.reach posBox == .never then return .leaf (.ctor ``Option.none)
  return cert

/-- The reductions behind the facts of an operator at one of its instances, and which of its inputs
are value inputs. -/
structure Reductions where
  need : Tree
  hasRule : Tree
  kernel : Tree
  values : Array Bool
  jvp : Tree
  cert : Tree
  ibp : Tree
  crown : Tree
  deriving Inhabited

/-- Where a property of an operator holds: at every attribute, at some attributes, at none. -/
inductive Extent where
  | all
  | some
  | none
  deriving Inhabited, BEq

/-- The extent of a cover at the attributes, or the error `what does not reduce` with the reason.
-/
def Cover.extent (what : String) : Cover → MetaM Extent
  | .every => pure .all
  | .some => pure .some
  | .never => pure .none
  | other => throwError "{what} does not reduce: {other.text}"

/-- The facts of an operator that the guide's operator tables render. -/
structure Facts where
  /-- The constructor of `TorchLean.Op`. -/
  name : Name
  /-- The attributes the facts are read at, other than by a split into constructors (`withOp`): an
  element at the scalar, a reduction order at the left fold, a list the input ports are computed
  from at two entries, a natural number at the least value its hypotheses allow. -/
  fixed : Array String
  /-- Where the operator has a rule (`Op.isRuleAdmissible`). Only `Op.custom`, whose rule comes from
  its node's program, has none. -/
  rule : Extent
  /-- The classes of the capabilities that `Op.need` asks the scalar for, in the order the reduction
  meets them, each with where it is needed. Empty for an operator without a rule. -/
  needs : Array (String × Extent)
  /-- Whether some attribute needs no capability. -/
  needsNone : Bool
  /-- Where the LibTorch table has an entry (`TorchLean.LibTorch.OpKernel.ofOp`). -/
  libtorch : Extent
  /-- Which inputs are value inputs: where an input is one at some instance (`withOp`). -/
  values : Array Bool
  /-- The registered certificates, in registration order, with the fields of the rule each reads. -/
  certificates : Array (TorchLean.Op.CertEntry × RuleFields)
  /-- Where the rule has a forward mode (`Rule.jvp?`). -/
  jvp : Extent
  /-- Whether the certificate checker `TorchLean.CROWN.Op.cert?` has an arm. -/
  checker : Bool
  /-- Whether interval propagation `TorchLean.CROWN.Op.ibp?` has an arm. -/
  ibp : Bool
  /-- Whether the backward sweep of CROWN `TorchLean.CROWN.Op.backwardRule` passes the coefficient
  on through an arm of its own. -/
  crown : Bool
  deriving Inhabited

/-- The kinds of the certificates registered for the pullback at the input `k`: those that read the
backward or the prepared node and not the forward mode, and list `k` or no input. -/
def Facts.pullbackKinds (facts : Facts) (k : Nat) : Array Name :=
  facts.certificates.filterMap fun (entry, f) =>
    if !f.jvp && (f.backward || f.prepare) && (entry.inputs.isEmpty || entry.inputs.contains k)
    then some entry.kind else none

/-- The kinds of the certificates registered for the forward mode. -/
def Facts.tangentKinds (facts : Facts) : Array Name :=
  facts.certificates.filterMap fun (entry, f) => if f.jvp then some entry.kind else none

/-- Whether an `enclosure` certificate is registered for the operator. -/
def Facts.enclosed (facts : Facts) : Bool :=
  facts.certificates.any (·.1.kind == `enclosure)

/-- The reductions of `k` at each instance of the constructor `c` (`withOp`), for each the tree of a
reduction (the reduction itself where `c` has one instance, and otherwise a split of the attributes
into the instances), and the attributes `withOp` fixed, once each. -/
def atInstances (c : Name) (k : Expr → MetaM α) :
    MetaM (Array α × ((α → Tree) → Tree) × Array String) := do
  let fixed ← IO.mkRef #[]
  let rs ← withOp c true k fixed
  let fixed := (← fixed.get).foldl (fun out a => if out.contains a then out else out.push a) #[]
  return (rs, (fun f => match rs with | #[r] => f r | _ => .attr (rs.map f)), fixed)

/-- The facts of the constructor `c` of `TorchLean.Op`. -/
def facts (c : Name) : MetaM Facts := do
  let (rs, tree, fixed) ← atInstances c fun op => do
    let facts ← factsOf op
    let need ← run #[] (← mkAppM ``TorchLean.Op.need #[op]) {} none facts
    let hasRule ← run #[] (← mkAppM ``TorchLean.Op.isRuleAdmissible #[op]) {} posBool facts
    let kernel ← run #[] (← mkAppM ``TorchLean.LibTorch.OpKernel.ofOp #[op]) {} posOpt facts
    let some values ← valueInputs op | throwError "the input ports of {c} do not reduce"
    let jvp ← jvpLeaves op posBool
    let n := values.size
    let cert ← checkerLeaves op n
    let ibp ← boundLeaves ``TorchLean.CROWN.Op.ibp? op n {} posBox
    let crown ← boundLeaves ``TorchLean.CROWN.Op.backwardRule op n crownStops posOwn
    return ({ need, hasRule, kernel, values, jvp, cert, ibp, crown } : Reductions)
  let width := rs.foldl (fun w r => max w r.values.size) 0
  let values := (Array.range width).map fun j => rs.any (·.values.getD j false)
  let rule ← match (tree (·.hasRule)).cover posBool with
    | .never =>
      unless c == ``TorchLean.Op.custom do throwError "{c} has no rule at any attribute"
      pure .none
    | other => other.extent s!"whether {c} has a rule"
  let mut needs : Array (String × Extent) := #[]
  let mut needsNone := false
  if rule != Extent.none then
    let need := tree (·.need)
    for l in need.leaves do
      let .ctor n := l | throwError "the capability {c} needs does not reduce: {l.text}"
      if n == ``TorchLean.Op.Need.none then
        needsNone := true
      else
        let some cls := needClasses.lookup n
          | throwError "the capability {c} needs does not reduce: {l.text}"
        unless needs.any (·.1 == cls) do
          let extent ← (need.cover fun | .ctor m => some (m == n) | _ => none).extent
            s!"where {c} needs {cls}"
          needs := needs.push (cls, extent)
  let libtorch ← ((tree (·.kernel)).cover posOpt).extent s!"the LibTorch entry of {c}"
  let certificates ← certsOf c
  let jvp ← ((tree (·.jvp)).cover posBool).extent s!"whether {c} has a forward mode"
  if jvp == Extent.none && certificates.any (·.2.jvp) then
    throwError "{c} has certificates of a forward mode and no forward mode"
  let arm (label : String) (t : Tree) (pos : Leaf → Option Bool) : MetaM Bool :=
    match t.reach pos with
    | .every => pure true
    | .never | .vacuous => pure false
    | other => throwError "the {label} arm of {c} does not reduce: {other.text}"
  return { name := c, fixed, rule, needs, needsNone, libtorch, values, certificates, jvp,
           checker := ← arm "checker" (tree (·.cert)) posBox,
           ibp := ← arm "IBP" (tree (·.ibp)) posBox,
           crown := ← arm "CROWN" (tree (·.crown)) posOwn }

/-- Further facts of an operator: its generated kernel and the flags of its rule. -/
structure Extras where
  /-- Where the generated CUDA table has an entry (`TorchLean.LibTorch.OpKernel.generated`). -/
  generated : Extent
  /-- Where the rule has an alias rule, for two inputs that are one node (`Rule.alias?`). -/
  aliasRule : Extent
  /-- Where the rule's backward is a surrogate it chooses and not the derivative of its forward
  (`Rule.surrogate`). -/
  surrogate : Extent
  /-- Where the rule's forward computes on the numbers its inputs stand for, so that its routes have
  a numerical analysis (`Rule.numerical`). -/
  numerical : Extent
  deriving Inhabited

/-- The further facts of the constructor `c` of `TorchLean.Op` (`Extras`). A flag of the rule is
false where the operator has no rule. -/
def extras (c : Name) : MetaM Extras := do
  let (_, tree, _) ← atInstances c fun op => do
    let generated ← run #[] (← mkAppM ``TorchLean.LibTorch.OpKernel.generated #[op]) {} posOpt
      (← factsOf op)
    let flag (field : Name) (isSome : Bool) : MetaM Tree :=
      ruleLeaves op (pos := posBool) fun r => do
        let value ← mkAppM field #[r]
        if isSome then mkAppM ``Option.isSome #[value] else pure value
    return #[generated, ← flag ``TorchLean.Op.Rule.alias? true,
      ← flag ``TorchLean.Op.Rule.surrogate false, ← flag ``TorchLean.Op.Rule.numerical false]
  let extentAt (i : Nat) (pos : Leaf → Option Bool) (what : String) : MetaM Extent :=
    ((tree (·[i]!)).cover pos).extent s!"{what} of {c}"
  return { generated := ← extentAt 0 posOpt "the generated CUDA entry",
           aliasRule := ← extentAt 1 posBool "the alias rule",
           surrogate := ← extentAt 2 posBool "the surrogate flag",
           numerical := ← extentAt 3 posBool "the numerical flag" }

/-- The constructors of `TorchLean.Op`, in declaration order. -/
def opCtors : CoreM (List Name) := do
  let some (.inductInfo table) := (← getEnv).find? ``TorchLean.Op
    | throwError "`TorchLean.Op` is not an inductive type"
  return table.ctors

/-! ## JSON -/

/-- The kinds among `kinds`, once each, in the order of `TorchLean.Op.certKinds`. -/
def orderedKinds (kinds : Array Name) : List Name :=
  TorchLean.Op.certKinds.filter kinds.contains

/-- The roundoff analyses that `#roundoff_coverage` registered for the constructor `c`, as the
number of analyzed routes with each outcome, in the order proved, conditional, unsupported, failed.
Every outcome is listed, with `0` where no route has it. -/
def roundoffCounts (c : Name) : CoreM (Array (String × Nat)) := do
  let entries := (TorchLean.Roundoff.coverageExtension.getState (← getEnv)).filter
    (·.operator == c)
  let count (s : TorchLean.Roundoff.CoverageStatus) := (entries.filter (·.status == s)).size
  return #[("proved", count .proved), ("conditional", count .conditional),
    ("unsupported", count .unsupported), ("failed", count .failed)]

end TorchLeanBlueprint.OpFacts
