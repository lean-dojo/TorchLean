/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Kernel.Function
public import TorchLean.NN.Builder
public import TorchLean.NN.IR.Program
public import TorchLean.NN.Tape.AdjointOp
public import TorchLean.CUDA.Kernel.Map
public import TorchLean.Tensor.Context.Real
public import Mathlib.Analysis.Calculus.Deriv.Basic

/-!
# Custom operators

`custom_op` declares an operator from its formula on one scalar:

```lean
custom_op softsign (x : α) : α := x / (1 + Algebraic.abs x)

#eval softsign.run ([-2, 0.5, 3] : Tensor Float32 [3])  -- [-0.666667, 0.333333, 0.750000]
```

For `custom_op f (x₁ : α) … (xₙ : α) : α := body` it declares, under the current namespace:

* `f`, the formula at every scalar `α` with a `Context α`. It is the body evaluated with that
  scalar's arithmetic: exact at `ℝ`, and bit for bit the configured arithmetic at a FloatLib
  format. `f.run` and `f.zipWith` are `Function.run` and `Function.zipWith` by dot notation.
  Every scalar of the library has a `Context`, so the command asks for it even where the body
  needs less.
* `f.apply` and `f.layer`, for a body of one or two arguments that the tape records: `f` on `Ops`
  references, recorded on the tape as the operators of its body, and the layer of
  `nn.Sequential![...]` that applies it (for two arguments, the layer that combines two branches).
  A body of one argument that branches on it cannot be recorded on a whole tensor; it is recorded
  on one scalar and run entry by entry (`autograd.Recording.elementwise`), which the command
  reports. On the GPU each entry's branch then synchronizes to Lean.
* `f.kernel α`: the GPU program of `f` with the proof that it computes `f` at `α`
  (`Kernel.Elementwise`), or the reason there is none. The kernel language has `+`, `-`, `*`,
  `/`, negation, `fma`, comparisons and `if`, so a body with `abs`, `exp` or `sigmoid` has no
  kernel, and `f.run (device := .cuda)` fails at a GPU scalar unless `grad := true` records it on
  the tape. Such an operator runs on the GPU through the tape, as `f.layer` (softsign's
  `softsign.layer`). The program's `gradient` and `tangent` are derived kernels.
  `Kernel.Expr.map_gradient_eq_adjoint` is a statement over `ℝ`: the gradient kernel, read with
  real arithmetic, computes the adjoint of the derivative of a real function `F` at a point where
  the real reading of the program agrees with `F` nearby and is regular, with no zero divisor and
  no tie in a comparison (`Kernel.Expr.Regular`). Run at a floating-point scalar, the gradient
  kernel is a rounded evaluation of that real program, and the theorem does not bound its error.
* `f.op scalar s` and `f.register env scalar s kernel`: `f` as the IR operator `Op.custom` named
  `CustomOp.wireName "N.f#<fingerprint>" scalar s`, whose fingerprint changes with the formula
  (`CustomOp.fingerprint`), and the environment that runs it by the program of a
  certified kernel. A recorded graph holds the operators of the body, not `f.op`. These two are
  for graphs written by hand, and for saved graphs loaded by `Artifact.load` or
  `FlowArtifact.load` with the environment of `f.register` (`IR.load` registers no custom program).
* With `TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp` imported where the operator is
  declared, `f.mixedError`: the roundoff bound of the formula, registered for the analysis.

Options after `where` give derivatives:

```lean
custom_op gate (x y : α) : α := x * y + x
where
  derivative x := y + 1
  derivative y := x
```

* `derivative x := t` declares `t`, with every argument in scope, as the derivative of the
  formula in `x` (`f.derivative` for one argument, `f.derivative_x` for several). Give one for
  every argument or none. The tape then sends `∂f/∂x * g` to each argument `x` at the output
  gradient `g`, and the value stays bit for bit the formula's. Nothing checks `t` against the
  formula; for one argument the generated `f.run` records `f.apply`, and `f.vjp` is the same
  rule as a `VJPOp`.
* `hasDerivAt := proof`, for one argument, proves `∀ x : ℝ, HasDerivAt (f (α := ℝ))
  (f.derivative x) x` as `f.hasDerivAt`, and declares `f.adjoint`, the `Tape.AdjointOp` at `ℝ`
  whose tangent is `dx ↦ f.derivative x * dx`. A formula without a derivative at some point has
  no such proof.

An error in the formula or a derivative stops the command. A declaration the formula does not
support is left out with a message: the tape operator and the layer for three or more arguments
or for a body the tape cannot record, and the roundoff bound of a formula outside the analysis.
-/

@[expose] public section

namespace TorchLean.CustomOp

/-- The registry name of the operator `name` at `scalar` on inputs of shape `s`. Entries of one
operator at different scalars or shapes have different names, so one `IR.Program.Env` holds all
of them. `custom_op` passes as `name` the declaration's name followed by `#` and a fingerprint of
the formula's source text (`CustomOp.fingerprint`), so a saved graph that names an operator does
not run against a changed formula of the same name. -/
def wireName (name : String) (scalar : IR.DType) (s : Shape) : String :=
  s!"{name} {scalar} {s}"

open Ops (Ref)

variable {α : Type} [Storage α] [Context α] {s : Shape} {m : Type → Type} [Monad m] [Ops m α]

/-- The reference `value` with the gradient and tangent of `Σ slope * x` over `terms`: each `x`
receives `slope * g` at the output gradient `g`, and `value` and the slopes, detached, receive
none. At a scalar without differentiation metadata the result is `value` bit for bit
(`Op.straightThrough`). Without terms it is `value` detached. -/
def withSlopes (value : Ref (m := m) (α := α) s)
    (terms : List (Ref (m := m) (α := α) s × Ref (m := m) (α := α) s)) :
    m (Ref (m := m) (α := α) s) := do
  let products ← terms.mapM fun (slope, x) => do
    Ops.apply (.mul (s := s)) ((← Ops.apply (.detach (s := s)) (slope, ())), x, ())
  match products with
  | [] => Ops.apply (.detach (s := s)) (value, ())
  | p :: ps => do
      let encoded ← ps.foldlM (fun e p => Ops.apply (.add (s := s)) (e, p, ())) p
      Ops.apply (.straightThrough (s := s)) (encoded, value, ())

/-- The program `value` of one argument with the gradient of the derivative `slope`
(`withSlopes`). -/
def recordUnary (value slope : Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s))
    (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) s) := do
  withSlopes (← value x) [(← slope x, x)]

/-- The program `value` of two arguments with the gradient of the derivatives `slopeX` and
`slopeY` in them (`withSlopes`). -/
def recordBinary
    (value slopeX slopeY :
      Ref (m := m) (α := α) s → Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s))
    (x y : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) s) := do
  withSlopes (← value x y) [(← slopeX x y, x), (← slopeY x y, y)]

omit [Monad m] [Ops m α] in
/-- A backward that multiplies the output gradient by `d x` at every entry is the adjoint of the
tangent map that multiplies the input tangent by `d x`. -/
theorem isAdjointPair_scale {α : Type} [Storage α] [CommSemiring α] {s : Shape} {d : α → α}
    {backward : α → α → α} (h : ∀ x g, backward x g = d x * g) :
    Tape.IsAdjointPair (σ := s) (τ := s) (fun x dx => Tensor.zipWith (fun x v => d x * v) x dx)
      (fun x δ => Tensor.zipWith backward x δ) := by
  intro x dx δ
  simp only [Tensor.dotProduct, Tensor.zipWith_apply, h, mul_assoc, mul_left_comm]

end TorchLean.CustomOp

end

public meta section

namespace TorchLean.CustomOp

open Lean Elab Command

/-- The fingerprint of a formula's source text: the hash of the text with its whitespace removed,
in decimal. Two formulas with the same text up to whitespace get the same fingerprint, and a
changed formula almost surely a different one. -/
def fingerprint (source : String) : String :=
  toString (hash (source.foldl (fun text c => if c.isWhitespace then text else text.push c) ""))

/-- An option of `custom_op`: the derivative of the formula in one of its arguments, with all of
them in scope, or the proof that the derivative of a formula of one argument is its derivative
over `ℝ`. -/
syntax customOpOption := (&"derivative" ident " := " term) <|> (&"hasDerivAt" " := " term)

/-- Declare an operator from its formula on one scalar. See the module documentation for the
declarations it generates. -/
syntax (name := customOp) (docComment)? "custom_op " ident (ppSpace bracketedBinder)+ " : " term
  " := " term (ppDedent(ppLine) " where" sepByIndentSemicolon(customOpOption))? : command

/-- A documentation comment with the text `text`. -/
def doc (text : String) : TSyntax ``Parser.Command.docComment :=
  ⟨mkNode ``Parser.Command.docComment
    #[mkAtom "/--", mkNode ``Parser.Command.commentBody #[mkAtom text, mkAtom "-/"]]⟩

/-- The number of errors logged so far by the current command. -/
def errorCount : CommandElabM Nat :=
  return (← get).messages.toList.countP (·.severity == .error)

/-- Elaborate the first of `commands` that elaborates without an error, and return its position.
Where none does, nothing is declared, the error of the last is reported as information, and the
result is `none`. -/
def elabFirst (label : String) (commands : List Syntax) : CommandElabM (Option Nat) := do
  let saved ← get
  let mut failure : MessageLog := {}
  for (command, i) in commands.zipIdx do
    modify fun state => { state with messages := {} }
    elabCommand command
    let messages := (← get).messages
    unless messages.hasErrors do
      modify fun state => { state with messages := saved.messages ++ messages }
      return some i
    failure := messages
    set saved
  let text ← (failure.toList.find? (·.severity == .error)).mapM (·.toString)
  logInfo m!"custom_op: no {label}: {text.getD "an error"}"
  return none

/-- Elaborate `custom_op`: declare the formula, then each declaration of the module documentation
that the formula supports. `bound? f name arity` declares the roundoff bound of the formula
`name` of `arity` arguments, written as `f`, where the roundoff analysis is loaded. Theorems are
elaborated in order, so that `elabFirst` sees their errors. -/
def elabWith (bound? : Option (Ident → Name → Nat → CommandElabM Unit)) : CommandElab := fun stx =>
    withScope (fun scope => { scope with opts := scope.opts.setBool `Elab.async false }) do
  let f : Ident := ⟨stx[2]⟩
  let binders : Array (TSyntax ``Parser.Term.bracketedBinder) := stx[3].getArgs.map (⟨·⟩)
  let result := stx[5]
  let options := if stx[8].isNone then #[] else stx[8][1].getSepArgs
  unless result.isIdent do
    throwErrorAt result "custom_op: the result type must be a type variable, such as `α`"
  let a : Ident := ⟨result⟩
  let mut arguments : Array Ident := #[]
  for binder in binders do
    let `(bracketedBinder| ($xs* : $type)) := binder |
      throwErrorAt binder "custom_op: expected an explicit argument `(x : {a.getId})`"
    unless type.raw.isIdent && type.raw.getId == a.getId do
      throwErrorAt type "custom_op: every argument must have the result type `{a.getId}`"
    for x in xs do
      unless x.raw.isIdent do throwErrorAt x "custom_op: every argument needs a name"
      arguments := arguments.push ⟨x.raw⟩
  let arity := arguments.size
  -- The options, by argument for the derivatives.
  let mut derivatives : Array (Option Term) := arguments.map fun _ => none
  let mut hasDerivAt? : Option Term := none
  for option in options do
    let option := option[0]
    if option[0].getAtomVal == "derivative" then
      let x := option[1]
      let some i := arguments.findIdx? (·.getId == x.getId) |
        throwErrorAt x "custom_op: `{x.getId}` is not an argument of `{f.getId}`"
      if derivatives[i]!.isSome then
        throwErrorAt option "custom_op: a second derivative in `{x.getId}`"
      derivatives := derivatives.set! i (some ⟨option[3]⟩)
    else
      if hasDerivAt?.isSome then throwErrorAt option "custom_op: a second `hasDerivAt`"
      hasDerivAt? := some ⟨option[2]⟩
  let derivatives? := derivatives.mapM id
  if derivatives?.isNone && derivatives.any (·.isSome) then
    throwErrorAt stx[8] "custom_op: give a derivative in every argument, or none"
  if hasDerivAt?.isSome && (arity != 1 || derivatives?.isNone) then
    throwErrorAt stx[8] "custom_op: `hasDerivAt` is for a formula of one argument with its \
      derivative"
  let name := (← getCurrNamespace) ++ f.getId
  let wire := toString name
  -- The IR operator's name carries the formula's fingerprint: see `CustomOp.wireName`.
  let opWire := wire ++ "#" ++
    TorchLean.CustomOp.fingerprint ((stx[3].reprint.getD "") ++ ":=" ++ (stx[7].reprint.getD ""))
  let sub (suffix : String) : Ident := mkIdentFrom f (f.getId ++ Name.mkSimple suffix)
  -- Binders of the generated signatures: readable names that differ from the user's.
  let used := arguments.map (·.getId) |>.push a.getId
  let fresh (base : String) : Ident := Id.run do
    let mut n := Name.mkSimple base
    while used.contains n do n := n.appendAfter "'"
    return mkIdent n
  let (s, m, ops, σ, R) := (fresh "s", fresh "m", fresh "ops", fresh "σ", fresh "R")
  let (env, scalar, kernel, compilation) :=
    (fresh "env", fresh "scalar", fresh "kernel", fresh "compilation")
  let formula ← `(($f ($a:ident := $a)))
  let docComment : TSyntax ``Parser.Command.docComment := if stx[0].isNone then
      doc s!"`{f.getId}`, an operator declared by `custom_op`, at every scalar with a `Context`."
    else ⟨stx[0][0]⟩
  let errors ← errorCount
  elabCommand (← `($docComment:docComment
    def $f {$a : Type} [TorchLean.Context $a] $binders* : $a := $(⟨stx[7]⟩)))
  if (← errorCount) > errors then return
  -- The derivatives, `f.derivative` for one argument and `f.derivative_x` in `x` for several.
  let derivativeNames := arguments.map fun x =>
    if arity == 1 then sub "derivative" else sub s!"derivative_{x.getId}"
  if let some terms := derivatives? then
    for (x, d, term) in arguments.zip (derivativeNames.zip terms) do
      elabCommand (← `($(doc s!"The derivative of `{f.getId}` in `{x.getId}`, declared with the \
          operator."):docComment
        def $d {$a : Type} [TorchLean.Context $a] $binders* : $a := $term))
    if (← errorCount) > errors then return
  -- The tape operator: the formula recorded at any shape, or a recording on one scalar applied
  -- to every entry, which records a branch of the formula at the entry that selects it. With
  -- derivatives, the recorded value carries their gradient.
  let recorded ← if arity > 2 then pure none else do
    -- The type of the program at `shape`, and the program: each recorded function is ascribed
    -- its type, so that the recorder sees the monad.
    let programType (shape : Term) : CommandElabM Term := do
      let ref ← `(@TorchLean.Ops.Ref $m $a _ _ _ $shape)
      if arity == 1 then `($ref → $m $ref) else `($ref → $ref → $m $ref)
    let program (shape : Term) : CommandElabM Term := do
      let type ← programType shape
      let record (g : Ident) : CommandElabM Term :=
        `((record_function% ($g ($a:ident := $a)) : $type))
      match derivativeNames.toList, derivatives?.isSome with
      | [d], true => `(TorchLean.CustomOp.recordUnary $(← record f) $(← record d))
      | [dx, dy], true =>
          `(TorchLean.CustomOp.recordBinary $(← record f) $(← record dx) $(← record dy))
      | _, _ => record f
    let applyType ← programType s
    let entries := if arity == 1 then "every entry of an `Ops` reference"
      else "corresponding entries of two `Ops` references"
    let gradient := if derivatives?.isSome then "with the gradient of its declared derivatives"
      else "whose gradient is the chain rule of those operators"
    let apply (value : Term) : CommandElabM Syntax := `($(doc s!"`{f.getId}` on {entries}, \
        recorded on the tape as the operators of its body, {gradient}."):docComment
      def $(sub "apply") {$a : Type} [TorchLean.Storage $a] [TorchLean.Context $a]
          {$s : TorchLean.Shape} {$m : Type → Type} [Monad $m] [$ops : TorchLean.Ops $m $a] :
          $applyType := $value)
    let direct ← apply (← program s)
    let entrywise ← apply (← `(@TorchLean.autograd.Recording.program $a _ $s $s
      (TorchLean.autograd.Recording.elementwise
        { context := inferInstance, program := fun {$m} _ _ => $(← program (← `([]))) })
      $m _ $ops))
    let chosen ← elabFirst s!"tape operator for {f.getId}"
      (if arity == 1 then [direct, entrywise] else [direct])
    if chosen == some 1 then
      logInfo m!"custom_op: {f.getId} records on one scalar and runs entry by entry; on the GPU \
        each entry's branch synchronizes to Lean"
    pure chosen
  if recorded.isNone && arity > 2 then
    logInfo m!"custom_op: no tape operator for {f.getId}: the recorder takes one or two arguments"
  if recorded.isSome && arity == 1 then
    elabCommand (← `($(doc s!"`{f.getId}` as a layer of `nn.Sequential![...]`, of kind \
        `{wire}`."):docComment
      def $(sub "layer") {$s : TorchLean.Shape} :
          TorchLean.nn.Builder (TorchLean.nn.Sequential $s $s) :=
        pure (TorchLean.nn.Sequential.fromLayer
          { kind := $(quote wire), stateShapes := [], init := .nil
            forward := fun _ {β} _ _ => fun {n} _ _ => fun x =>
              @$(sub "apply") β _ _ $s n _ _ x })))
  if recorded.isSome && arity == 2 then
    let (first, second) := (mkIdent `first, mkIdent `second)
    elabCommand (← `($(doc s!"The layer that runs `first` and `second` on its input and combines \
        their outputs by `{f.getId}`, of kind `{wire}` (`nn.Layer.combineBranches`)."):docComment
      def $(sub "layer") {$σ $s : TorchLean.Shape}
          ($first $second : TorchLean.nn.Builder (TorchLean.nn.Sequential $σ $s)) :
          TorchLean.nn.Builder (TorchLean.nn.Sequential $σ $s) := do
        let first ← ($first:term)
        let second ← ($second:term)
        pure (TorchLean.nn.Sequential.fromLayer
          (TorchLean.nn.Layer.combineBranches $(quote wire) first second
            fun {β} _ _ {n} _ _ x y => @$(sub "apply") β _ _ $s n _ _ x y))))
  -- With derivatives, `Function.run` would record the body's gradient: `f.run` takes its place.
  if recorded.isSome && arity == 1 && derivatives?.isSome then
    let (value, device, grad, gpuScalar) :=
      (fresh "value", fresh "device", fresh "grad", fresh "gpuScalar?")
    elabCommand (← `($(doc s!"`{f.getId}` on every entry of a tensor on `device`, as \
        `Function.run`. With `grad := true` the tape holds `{f.getId}.apply`, whose gradient is \
        the declared derivative."):docComment
      def $(sub "run") {$a : Type} [TorchLean.Storage $a] [TorchLean.Context $a]
          [TorchLean.TensorTransfer $a] {$s : TorchLean.Shape} ($value : TorchLean.Tensor $a $s)
          ($device : TorchLean.Backend.Device := .cpu) ($grad : Bool := false)
          ($gpuScalar : Option (TorchLean.Kernel.Scalar $a) := by
            first | exact some inferInstance | exact none)
          ($compilation : Except String (TorchLean.Kernel.Elementwise 1 $formula) := by
            prepare_tensor_function) :
          IO (match (generalizing := false) $grad:ident with
            | false => TorchLean.Tensor $a $s
            | true => TorchLean.autograd.TapedValue $a $s $s) :=
        match $grad:ident with
        | false => TorchLean.Kernel.mapOnDevice $formula $value $device $gpuScalar $compilation
        | true => TorchLean.autograd.Recording.run
            { context := inferInstance, program := $(sub "apply") } $value $device))
  elabCommand (← `($(doc s!"The GPU program of `{f.getId}` at the scalar `{a.getId}`, with the \
      proof that it computes the formula at that scalar, or why the formula has none. Its \
      `program.gradient` and `program.tangent` are the derived gradient and tangent \
      kernels."):docComment
    def $(sub "kernel") ($a : Type) [TorchLean.Context $a]
        ($compilation : Except String (TorchLean.Kernel.Elementwise $(quote arity) $formula) := by
          prepare_tensor_function) :
        Except String (TorchLean.Kernel.Elementwise $(quote arity) $formula) :=
      $compilation))
  let ports ← `([$(← arguments.mapM fun _ => `(.value $s)),*])
  let inputs ← `([$(arguments.map fun _ => (s : Term)),*])
  elabCommand (← `($(doc s!"`{f.getId}` at `scalar` on tensors of shape `s` as an IR operator: \
      the custom operator `CustomOp.wireName \"{opWire}\" scalar s`."):docComment
    def $(sub "op") ($scalar : TorchLean.IR.DType) ($s : TorchLean.Shape) :
        TorchLean.Op $ports [.value $s] :=
      TorchLean.Op.custom (TorchLean.CustomOp.wireName $(quote opWire) $scalar $s) $inputs $s))
  elabCommand (← `($(doc s!"`env` with the program of `kernel`, which computes `{f.getId}`, \
      registered for `{f.getId}.op scalar s`."):docComment
    def $(sub "register") {$R : TorchLean.IR.Program.Machine} ($env : TorchLean.IR.Program.Env $R)
        ($scalar : TorchLean.IR.DType) ($s : TorchLean.Shape)
        [TorchLean.Context (TorchLean.IR.Program.Machine.Carrier $R $scalar)]
        ($kernel : TorchLean.Kernel.Elementwise $(quote arity)
          ($f ($a:ident := TorchLean.IR.Program.Machine.Carrier $R $scalar))) :
        TorchLean.IR.Program.Env $R :=
      { $env with
        custom := fun name =>
          if name = TorchLean.CustomOp.wireName $(quote opWire) $scalar $s then
            some { scalar := $scalar, inputs := $inputs, output := $s
                   program := TorchLean.Kernel.Elementwise.program $kernel }
          else TorchLean.IR.Program.Env.custom $env name }))
  if let (some #[_], #[d], #[x]) := (derivatives?, derivativeNames, arguments) then
    elabCommand (← `($(doc s!"`{f.getId}` on every entry, with the backward that multiplies the \
        output gradient by `{f.getId}.derivative`, the gradient of `{f.getId}.apply`."):docComment
      def $(sub "vjp") {$a : Type} [TorchLean.Storage $a] [TorchLean.Context $a]
          {$s : TorchLean.Shape} : TorchLean.VJPOp $a $s $s :=
        { forward := TorchLean.Tensor.map $formula
          backward := fun x g => TorchLean.Tensor.zipWith (fun x g => $d x * g) x g }))
    if let some proof := hasDerivAt? then
      elabCommand (← `($(doc s!"`{f.getId}.derivative` is the derivative of `{f.getId}` over \
          `ℝ`."):docComment
        theorem $(sub "hasDerivAt") :
            ∀ $x : ℝ, HasDerivAt ($f ($a:ident := ℝ)) ($d ($a:ident := ℝ) $x) $x := $proof))
      if (← errorCount) > errors then return
      elabCommand (← `($(doc s!"The certificate that the backward of `{f.getId}.vjp` is the \
          adjoint of the tangent map `dx ↦ {f.getId}.derivative x * dx` at `ℝ`, the derivative \
          of `{f.getId}` by `{f.getId}.hasDerivAt`."):docComment
        noncomputable def $(sub "adjoint") {$s : TorchLean.Shape} :
            TorchLean.Tape.AdjointOp ℝ $s $s :=
          { op := $(sub "vjp")
            jvp := fun x dx => TorchLean.Tensor.zipWith (fun x v => $d x * v) x dx
            isAdjointPair := TorchLean.CustomOp.isAdjointPair_scale fun _ _ => rfl }))
  if let some bound := bound? then bound f name arity

/-- Elaborate `custom_op` where the roundoff analysis is not loaded. -/
@[command_elab customOp]
def elabCustomOp : CommandElab := elabWith none

end TorchLean.CustomOp

end
