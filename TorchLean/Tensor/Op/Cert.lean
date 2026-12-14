/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule
public meta import Lean.ScopedEnvExtension
public meta import Lean.Elab.Command
public meta import Lean.Elab.Tactic.Basic
public meta import Lean.Meta.Basic

/-!
# Certificates of registered operators

`@[op_cert Op.<operator> <kind>]` on a theorem records that the theorem is a correctness
certificate of that operator, and `@[op_cert Op.<operator> <kind> 2]` records that it concerns
only the listed input positions, the others held fixed. Each kind says what the theorem states:

* `algebraic`: the pullback is the adjoint of a selected tangent map, over a commutative semiring
  or over the reals, with no claim that the tangent map is a derivative.
* `derivative`: the tangent map is the Fréchet derivative and the pullback its adjoint, on the
  domain and shapes the theorem states.
* `convention`: a tangent rule or pullback fixed by an AD convention, not a derivative (`detach`,
  a subgradient).
* `prepared`: a prepared or compact pullback returns the dense one, beyond the `prepare_eq` field
  every rule carries.
* `roundoff`: a floating-point error bound of a route.
* `enclosure`: an interval encloses the operator's real forward value at every input, the interval
  transfer of the graph numerical certificate.
* `forward`: an equation whose left side applies the operator, such as the pure interpreter's
  forward of it, and whose right side is a source operation. The recorder of
  `TorchLean.NN.Autograd.Frontend` rewrites with it where unfolding does not identify the two.

`op_cert` checks that the operator is a constructor of `TorchLean.Op`, that the kind is one of
these and, when the operator's input list reduces to a literal list, that every listed position
is an input of it. It also checks that the declaration is a theorem whose statement mentions the
operator's rule (`TorchLean.Op.rule?` at that constructor), or for `forward` an equation whose left
side applies the constructor. For `algebraic`, `convention`, `prepared` and `roundoff` it does not
check that the statement says what its kind says, so these registrations are annotations, and the
library check counts them only as concerning a route. An `algebraic` certificate such as
`TorchLean.Op.tanh_jvp_adjoint`, for instance, states that the rule's forward-mode map `jvp?` and
its backward are adjoint.

For `enclosure` it checks the statement against `TorchLean.NumericalCertificate.TensorEnclosed I y`
(`TorchLean.Verify.NumericalCertificate.Enclosure`), where `I` is an interval in any binary format,
`y` is the first output, a value port, of the operator's real forward at its inputs, and lists no
positions. Every input must be a distinct variable of the statement that does not occur in the
operator, every other variable an argument of the operator, a parameter of the format of `I`, an
interval of the type of `I` or a proposition, and the propositions must pass the premise rules of
the `derivative` check below. The check does not relate `I` to the transfer.

For `derivative` it checks the statement against one proposition, `TorchLean.DerivCert f x δ v`
(`TorchLean.NN.FDeriv.DerivCert`). Here `f` is the real forward of the operator in the listed
inputs, with the value outputs collected in their L2 product and the other inputs fixed, `x` is the
point of the listed inputs in the L2 product of their tangent spaces, `δ` is a cotangent of the
value outputs, and `v` is the operator's backward at those inputs and `δ`. With no positions listed,
the listed inputs are the value inputs. A listed input that is not a value port is rejected. When
the inputs are a mapped list `l.map g`, as for `Op.cat`, they vary together and the point is their
family by position (`TorchLean.List.TProd.parts`). So do the inputs of a replicated list
`List.replicate n p` of a value port, as for `Op.mulDivJet`, read by position with
`TorchLean.List.TProd.replicateParts`; the list is recognized up to reducible unfolding. Leading
ports followed by a tail that does not reduce to its constructors, such as the mask ports
`Op.maskPorts masking s` of the attention operators, are read as the leading inputs and one fixed
input holding the tail's values; a listed position is a leading port. A
statement `HasFDerivAt f D x ∧ R` counts as `DifferentiableAt ℝ f x ∧ R`. The match is up to
definitional unfolding, and the kernel confirms it.
Every input and `δ` must be a distinct variable of the statement that does not occur in the
operator, and every other variable an argument of the operator or a proposition. The rules on the
propositions, the proofs the operator takes included, are: (a) none mentions `δ`, (b) each mentions
a variable or `decide` proves it, (c) none is `False` or an equation with a varying input as one
side, and (d) neither `simp_all` nor `omega` refutes them together. A proposition that is not an
argument of the operator is a domain premise. The match, the refutation and the kernel's check are
bounded in heartbeats. A failure is an error naming the theorem, the operator, the positions and
what failed. Arguments of the operator fixed to constants or to each other are allowed here, and
the library check counts only certificates that fix none.

`Op.certificates` lists the registrations of one operator and `#op_certs Op.<operator>` prints
them. `Op.derivEntry?` returns the result of the `derivative` check: the varying positions, the
domain premises, and whether the statement states the derivative itself.
-/

public meta section

open Lean Elab Command

namespace TorchLean.Op

/-- The certificate kinds of `op_cert`. -/
def certKinds : List Name :=
  [`algebraic, `derivative, `convention, `prepared, `roundoff, `enclosure, `forward]

/-- One registration: the operator constructor, the kind and the theorem. -/
structure CertEntry where
  /-- The constructor of `TorchLean.Op`. -/
  operator : Name
  /-- One of `certKinds`. -/
  kind : Name
  /-- The registered theorem. -/
  certificate : Name
  /-- The input positions it concerns, the others held fixed. An empty list means every input. -/
  inputs : List Nat := []
  deriving Inhabited, BEq, Repr

/-- The registered certificates, in registration order. -/
initialize certExtension : SimplePersistentEnvExtension CertEntry (Array CertEntry) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-- The result of the `derivative` check of `op_cert` on a registered certificate. -/
structure DerivEntry where
  /-- The registered theorem. -/
  certificate : Name
  /-- The input positions in which the forward is differentiated, in increasing order. It is empty
  when the inputs are a mapped list, which vary together. -/
  varying : List Nat
  /-- The names of the domain premises. -/
  premises : List Name
  /-- Whether the statement states the derivative itself, as `HasFDerivAt f D x ∧ …`. -/
  givesDerivative : Bool

/-- The results of the `derivative` check on the registered `derivative` certificates, in
registration order. -/
initialize derivExtension : SimplePersistentEnvExtension DerivEntry (Array DerivEntry) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-- The result of the `derivative` check on `certificate`, if it is a registered `derivative`
certificate. -/
def derivEntry? (env : Environment) (certificate : Name) : Option DerivEntry :=
  (derivExtension.getState env).find? (·.certificate == certificate)

/-- The ports of a list of ports after reducing it to its constructors, or `none` when it does not
reduce to them (as for `Op.cat` and `Op.custom`). -/
partial def literalPorts (ports : Expr) : Meta.MetaM (Option (List Expr)) := do
  let ports ← Meta.whnf ports
  if ports.isAppOfArity ``List.cons 3 then
    return (← literalPorts ports.appArg!).map (ports.appFn!.appArg! :: ·)
  if ports.isAppOfArity ``List.nil 1 then return some []
  return none

/-- The ports of a list of ports up to the first part that does not reduce to a constructor, and
that part, `none` when the list reduces to its constructors: the leading ports and the tail of
`p :: q :: Op.maskPorts masking s`. -/
partial def leadingPorts (ports : Expr) : Meta.MetaM (List Expr × Option Expr) := do
  let ports ← Meta.whnf ports
  if ports.isAppOfArity ``List.cons 3 then
    let (rest, tail) ← leadingPorts ports.appArg!
    return (ports.appFn!.appArg! :: rest, tail)
  if ports.isAppOfArity ``List.nil 1 then return ([], none)
  return ([], some ports)

namespace DerivCheck

open Meta

/-- The heartbeats, in thousands, of the match with the canonical proposition and of the kernel's
check of it. -/
def matchHeartbeats : Nat := 100000

/-- The heartbeats, in thousands, of the attempt to refute the premises. -/
def refuteHeartbeats : Nat := 4000

/-- Run `x` with at most `heartbeats` thousand heartbeats, counted from the call. The result is
`none` when `x` throws or runs out, and then the state is restored. -/
def withHeartbeatLimit? {α : Type} (heartbeats : Nat) (x : MetaM α) : MetaM (Option α) := do
  let s ← saveState
  tryCatchRuntimeEx
    (withTheReader Core.Context (fun c => { c with maxHeartbeats := heartbeats * 1000 }) <|
      withCurrHeartbeats do return some (← x))
    fun _ => do s.restore; return none

/-- Whether a port is a value port, and its kind. -/
def portKind (port : Expr) : MetaM (Bool × Expr) := do
  let kind ← Port.whnfKind (mkApp (mkConst ``TorchLean.Port.kind) port)
  return (Port.isScalarAt kind ``TorchLean.Port.Role.value, kind)

/-- The L2 product `WithLp 2 (t × …)` of a list of types, right-nested, the last factor
unwrapped. -/
def nestType (two : Expr) : List Expr → MetaM Expr
  | [] => throwError "op_cert: an empty product"
  | [t] => pure t
  | t :: ts => do mkAppM `WithLp #[two, ← mkAppM ``Prod #[t, ← nestType two ts]]

/-- The point of `nestType` with a list of coordinates. -/
def nestPoint (two : Expr) : List Expr → MetaM Expr
  | [] => throwError "op_cert: an empty product"
  | [x] => pure x
  | x :: xs => do mkAppM `WithLp.toLp #[two, ← mkAppM ``Prod.mk #[x, ← nestPoint two xs]]

/-- Coordinate `j` of a point `p` of the `nestType` of `n` factors. -/
def nestProj (p : Expr) : Nat → Nat → MetaM Expr
  | 0, _ | 1, _ => pure p
  | _ + 1, 0 => mkAppM `WithLp.fst #[p]
  | n + 1, j + 1 => do nestProj (← mkAppM `WithLp.snd #[p]) n j

/-- Component `i` of a tuple of nested pairs. -/
def tupleProj (t : Expr) : Nat → MetaM Expr
  | 0 => mkAppM ``Prod.fst #[t]
  | i + 1 => do tupleProj (← mkAppM ``Prod.snd #[t]) i

/-- The tuple of nested pairs of `xs`, ending in `()`. -/
def mkTuple : List Expr → MetaM Expr
  | [] => pure (mkConst ``Unit.unit)
  | x :: xs => do mkAppM ``Prod.mk #[x, ← mkTuple xs]

/-- The error of a statement that is not the canonical proposition of its kind: `what` names the
kind, the operator and the positions. -/
def reject {α : Type} (declaration : Name) (what why : MessageData) : MetaM α :=
  throwError "op_cert: {declaration} is not {what}: {why}"

/-- An instance of the class `cls` at the reals. -/
def realInstance (cls : Expr) : MetaM Expr := do
  let goal := mkApp cls (mkConst `Real)
  let some inst ← synthInstance? goal |
    throwError "op_cert: no instance {goal} for a certificate"
  return inst

/-- The operator whose rule (`TorchLean.Op.rule?`) the conclusion `body` mentions at the constructor
`operator`, its input ports, and its output ports as an expression and as a literal list. -/
def ruleOperator (fail : {α : Type} → MessageData → MetaM α) (operator : Name) (body : Expr) :
    MetaM (Expr × Expr × Expr × List Expr) := do
  let some app := body.find? fun e =>
      e.isAppOfArity ``TorchLean.Op.rule? 7 && e.appArg!.getAppFn.isConstOf operator |
    fail m!"its conclusion does not mention the rule of {operator}"
  let op := app.appArg!
  if op.hasLooseBVars then
    fail m!"the operator {op} depends on a bound variable"
  let opType ← whnf (← inferType op)
  unless opType.isAppOfArity ``TorchLean.Op 2 do
    fail m!"the operator has the type {opType}"
  let some outPorts ← literalPorts opType.appArg! |
    fail m!"its output ports {opType.appArg!} are not a literal list"
  return (op, opType.appFn!.appArg!, opType.appArg!, outPorts)

/-- The rule at the reals of the operator `op` from the ports `ins` to `outs`: `TorchLean.Op.rule?`
read with `Option.get`. -/
def realRule (op ins outs : Expr) : MetaM Expr := do
  let ruleOpt := mkAppN (mkConst ``TorchLean.Op.rule?) #[mkConst `Real,
    ← realInstance (mkConst ``TorchLean.Storage [Level.zero]),
    ← realInstance (mkConst ``TorchLean.Context),
    ← realInstance (mkConst ``TorchLean.Op.Capabilities), ins, outs, op]
  let isSome ← mkEq (← mkAppM ``Option.isSome #[ruleOpt]) (mkConst ``Bool.true)
  mkAppOptM ``Option.get #[none, ruleOpt, ← mkFreshExprMVar isSome]

/-- Check that each expression of `inputs`, its metavariables instantiated, is a variable among
`bs` that occurs neither in the operator `op` nor earlier in the list, and return them. The
message of each names it. -/
def distinctVariables (fail : {α : Type} → MessageData → MetaM α) (bs : Array Expr) (op : Expr)
    (inputs : List (Expr × MessageData)) : MetaM (Array Expr) := do
  let mut seen : Array Expr := #[]
  for (x, what) in inputs do
    let x ← instantiateMVars x
    unless x.isFVar && bs.contains x do
      fail m!"{what} is {x}, not a variable of the statement"
    if seen.contains x then
      fail m!"{what} is {x}, a variable already used for another input"
    if op.containsFVar x.fvarId! then
      fail m!"{what} is {x}, which occurs in the operator"
    seen := seen.push x
  return seen

/-- Whether `decide` proves the closed proposition `type`, within `refuteHeartbeats`. -/
def decidedTrue (type : Expr) : MetaM Bool := do
  let value? ← withHeartbeatLimit? refuteHeartbeats do
    let some inst ← synthInstance? (mkApp (mkConst ``Decidable) type) | return none
    return some (← withAtLeastTransparency .default <|
      whnf (mkApp2 (mkConst ``Decidable.decide) type inst))
  return value?.join.any (·.isConstOf ``Bool.true)

/-- Check the binders `bs` of a statement other than `seen`. Each is a proposition, an argument of
the operator `op`, or a binder that `allowed` admits (`kinds` lists the admitted binders in the
error). Every proposition passes the premise rules: (a) it does not mention `cotangent?`, (b) it
mentions a variable or `decide` proves it, (c) it is not `False` or an equation with one of
`varying` as one side, and (d) neither `simp_all` nor `omega` refutes them together, as
`refutation`, a goal of `False` in the context of `bs`. Return the propositions and the domain
premises, those that are not arguments of `op`. -/
def checkPremises (fail : {α : Type} → MessageData → MetaM α) (bs seen : Array Expr) (op : Expr)
    (allowed : Expr → MetaM Bool) (kinds : MessageData) (cotangent? : Option Expr)
    (varying : List Expr) (refutation : Expr) : MetaM (Array Name × Array Name) := do
  let arguments := op.getAppArgs
  let mut propositions := #[]
  let mut premises := #[]
  for b in bs do
    if seen.contains b then continue
    let type ← inferType b
    let name ← b.fvarId!.getUserName
    unless ← isProp type do
      if arguments.contains b || (← allowed b) then continue
      fail m!"the binder {name} is not a proposition, {kinds}"
    let premise {α : Type} (rule : String) (why : MessageData) : MetaM α :=
      fail m!"the premise {name} is rejected by rule ({rule}): {why}"
    if let some δ := cotangent? then
      if type.containsFVar δ.fvarId! then premise "a" m!"it mentions the cotangent"
    if (← whnfR type).isConstOf ``False then premise "c" m!"it is False"
    if let some (_, a, c) := type.eq? then
      if varying.contains a || varying.contains c then
        premise "c" m!"it fixes a varying input"
    unless type.hasFVar || (← decidedTrue type) do
      premise "b" m!"it mentions no variable and `decide` does not prove it"
    propositions := propositions.push name
    unless arguments.contains b do premises := premises.push name
  unless propositions.isEmpty do
    let s ← saveState
    let tactic ← `(tactic| first | (simp_all; done) | omega)
    let refuted ← withHeartbeatLimit? refuteHeartbeats do
      let goals ← Term.TermElabM.run' <|
        Tactic.run refutation.mvarId! (Tactic.evalTactic tactic)
      return goals.isEmpty
    s.restore
    if refuted == some true then
      fail m!"the premises {toString propositions.toList} are rejected by rule (d): `simp_all` \
        or `omega` refutes them"
  return (propositions, premises)

/-- Check with the kernel that `value` proves `type`, the canonical proposition of `declaration`
with the universe parameters `levelParams`, on a copy of the environment that is then dropped. -/
def kernelConfirms (fail : {α : Type} → MessageData → MetaM α) (declaration : Name)
    (levelParams : List Name) (type value : Expr) : MetaM Unit := do
  let type ← instantiateMVars type
  let value ← instantiateMVars value
  if type.hasMVar || value.hasMVar then
    fail m!"its statement leaves part of the canonical proposition undetermined"
  let decl := Declaration.thmDecl { name := declaration ++ `opCertCheck, levelParams, type, value }
  match (← getEnv).addDeclCore (matchHeartbeats * 1000).toUSize
      (maxRecDepth.get (← getOptions)).toUSize decl none with
  | .ok _ => pure ()
  | .error e =>
    fail m!"the kernel does not confirm the match: {e.toMessageData (← getOptions)}"

end DerivCheck

open Meta DerivCheck in
/-- Check that the statement of `declaration` is the canonical proposition `DerivCert f x δ v` of
`operator` at the input positions `positions` (the value inputs when empty), with domain premises
only, and return what it found. -/
def checkDerivCert (declaration operator : Name) (positions : List Nat) : MetaM DerivEntry := do
  unless (← getEnv).contains `TorchLean.DerivCert do
    throwError "op_cert: import TorchLean.NN.FDeriv.DerivCert to register a derivative \
      certificate"
  let real := mkConst `Real
  let instS ← realInstance (mkConst ``TorchLean.Storage [Level.zero])
  let two ← mkNumeral (mkConst `ENNReal) 2
  let info ← getConstInfo declaration
  forallTelescopeReducing info.type fun bs body => do
  let fail {α : Type} (positions : List Nat) (why : MessageData) : MetaM α :=
    reject declaration m!"a derivative certificate of {operator} at the inputs \
      {toString positions}" why
  let (op, ins, outs, outPorts) ← ruleOperator (fail positions) operator body
  let values ← (List.range outPorts.length).filterM fun o => return (← portKind outPorts[o]!).1
  if values.isEmpty then
    fail positions m!"{operator} has no value output"
  let tangent (port : Expr) : MetaM Expr :=
    whnf (mkApp3 (mkConst ``TorchLean.Port.Tangent) real instS port)
  let carrier (port : Expr) : MetaM Expr :=
    whnf (mkApp3 (mkConst ``TorchLean.Port.Carrier) real instS port)
  -- The cotangent `δ` of the value outputs, and the cotangent of every output it gives.
  let δ ← mkFreshExprMVar (← nestType two (← values.mapM fun o => tangent outPorts[o]!))
  let cot ← mkTuple (← (List.range outPorts.length).mapM fun o =>
    match values.idxOf? o with
    | some j => nestProj δ values.length j
    | none => pure (mkConst ``Unit.unit))
  let rule ← realRule op ins outs
  let output (y : Expr) : MetaM Expr := do nestPoint two (← values.mapM (tupleProj y ·))
  -- The varying positions, the input variables, the point, the forward and the pullback.
  -- Leading ports of a literal list, with a tail that does not reduce to its constructors held as
  -- one input that does not vary (the mask ports `Op.maskPorts masking s` of the attention
  -- operators), or no tail.
  let leading ← match ← leadingPorts ins with
    | (inPorts, none) => pure (some (inPorts, none))
    | (inPorts@(_ :: _), some tail) => pure (some (inPorts, some tail))
    | ([], some _) => pure none
  let (S, inputs, varying, p₀, f, v) ← match leading with
    | some (inPorts, tail?) => do
      let S ← if positions.isEmpty then
          (List.range inPorts.length).filterM fun i => return (← portKind inPorts[i]!).1
        else pure positions
      unless S.Pairwise (· < ·) do
        fail positions m!"the positions are not increasing"
      if S.isEmpty then
        fail positions m!"{operator} has no value input"
      for i in S do
        let some port := inPorts[i]? |
          fail positions m!"{operator} has {inPorts.length} inputs, not an input at {i}"
        let (isValue, kind) ← portKind port
        unless isValue do
          fail positions m!"input {i} is a {kind} port, not a value port"
      let xs ← inPorts.mapM fun port => do mkFreshExprMVar (← carrier port)
      let rest ← tail?.mapM fun tail => do
        mkFreshExprMVar (mkApp3 (mkConst ``TorchLean.Port.Values) real instS tail)
      let close (parts : List Expr) : MetaM Expr := match rest with
        | none => mkTuple parts
        | some rest => parts.foldrM (fun x t => mkAppM ``Prod.mk #[x, t]) rest
      let E ← nestType two (← S.mapM fun i => tangent inPorts[i]!)
      let f ← withLocalDeclD `p E fun p => do
        let t ← close (← (List.range xs.length).mapM fun i =>
          match S.idxOf? i with
          | some j => nestProj p S.length j
          | none => pure xs[i]!)
        mkLambdaFVars #[p] (← output (← mkAppM ``TorchLean.Op.Rule.forward #[rule, t]))
      let pullback ← mkAppM ``TorchLean.Op.Rule.backward #[rule, ← close xs, cot]
      pure (S, xs ++ rest.toList, S.map (xs[·]!), ← nestPoint two (S.map (xs[·]!)), f,
        ← nestPoint two (← S.mapM (tupleProj pullback ·)))
    | none => do
      let carrierOf := mkApp2 (mkConst ``TorchLean.Port.Carrier) real instS
      -- The family of the tangent spaces of the inputs by position, the tuple of a family of
      -- carriers and the family of a tuple over `β`: `List.TProd.ofParts` and `List.TProd.parts`
      -- of a mapped list `l.map g`, `List.TProd.ofReplicateParts` and `List.TProd.replicateParts`
      -- of a replicated list `List.replicate n p`.
      let replicated ← whnfR ins
      let (family, ofParts, parts) : Expr × (Expr → MetaM Expr) × (Expr → Expr → MetaM Expr) ←
        if replicated.isAppOfArity ``List.replicate 3 then do
          unless positions.isEmpty do
            fail positions m!"its input ports {ins} are a replicated list, whose inputs vary \
              together"
          let n := replicated.appFn!.appArg!
          let port := replicated.appArg!
          let (isValue, kind) ← portKind port
          unless isValue do
            fail positions m!"its replicated input ports are {kind} ports, not value ports"
          let family ← withLocalDeclD `i (mkApp (mkConst ``Fin) n) fun i => do
            mkLambdaFVars #[i] (← tangent port)
          pure (family,
            fun x =>
              mkAppOptM ``TorchLean.List.TProd.ofReplicateParts #[none, carrierOf, port, n, x],
            fun β x => mkAppOptM ``TorchLean.List.TProd.replicateParts #[none, β, port, n, x])
        else do
          let mapped ← whnf ins
          unless mapped.isAppOfArity ``List.map 4 do
            fail positions m!"its input ports {ins} are neither a literal list, a mapped list nor \
              a replicated list"
          unless positions.isEmpty do
            fail positions m!"its input ports {ins} are a mapped list, whose inputs vary together"
          let g := mapped.appFn!.appArg!
          let l := mapped.appArg!
          let family ← withLocalDeclD `i (mkApp (mkConst ``Fin) (← mkAppM ``List.length #[l]))
            fun i => do
              let port := (mkApp g (← mkAppM ``List.get #[l, i])).headBeta
              let (isValue, kind) ← portKind port
              unless isValue do
                fail positions m!"its mapped input ports are {kind} ports, not value ports"
              mkLambdaFVars #[i] (← tangent port)
          pure (family,
            fun x => mkAppOptM ``TorchLean.List.TProd.ofParts #[none, none, carrierOf, g, l, x],
            fun β x => mkAppOptM ``TorchLean.List.TProd.parts #[none, none, β, g, l, x])
      let E ← mkAppM `PiLp #[two, family]
      let xs ← mkFreshExprMVar (mkApp3 (mkConst ``TorchLean.Port.Values) real instS ins)
      let point (β tuple : Expr) : MetaM Expr := do mkAppM `WithLp.toLp #[two, ← parts β tuple]
      let f ← withLocalDeclD `p E fun p => do
        let t ← ofParts (← mkAppM `WithLp.ofLp #[p])
        mkLambdaFVars #[p] (← output (← mkAppM ``TorchLean.Op.Rule.forward #[rule, t]))
      let pullback ← mkAppM ``TorchLean.Op.Rule.backward #[rule, xs, cot]
      pure ([], [xs], [xs], ← point carrierOf xs, f,
        ← point (mkApp2 (mkConst ``TorchLean.Port.Tangent) real instS) pullback)
  let expected ← mkAppM `TorchLean.DerivCert #[f, p₀, δ, v]
  -- The goal of rule (d), in the context of the binders only.
  let refutation ← mkFreshExprMVar (mkConst ``False)
  withLocalDeclD `h body fun h => do
  let strong := body.isAppOfArity ``And 2 && body.appFn!.appArg!.isAppOf `HasFDerivAt
  let (target, proof) ← if strong then do
      let d ← mkAppM `HasFDerivAt.differentiableAt #[← mkAppM ``And.left #[h]]
      let rest ← mkAppM ``And.right #[h]
      pure (mkAnd (← inferType d) (← inferType rest), ← mkAppM ``And.intro #[d, rest])
    else pure (body, h)
  let some true ← withHeartbeatLimit? matchHeartbeats
      (withTransparency .default (isDefEq target expected)) |
    fail S m!"its statement is not `DerivCert f x δ v` with `f` the operator's forward in these \
      inputs, `x` a point of them, `δ` a cotangent of its value outputs and `v` its pullback of \
      `δ` at these inputs"
  -- Every input and the cotangent are distinct variables of the statement.
  let seen ← distinctVariables (fail S) bs op
    (inputs.zipIdx.map (fun (x, i) => (x, m!"input {i}")) ++ [(δ, m!"the cotangent")])
  let δ ← instantiateMVars δ
  let varying ← varying.mapM instantiateMVars
  -- Every other binder is an argument of the operator or a proposition. Every proposition passes
  -- the premise rules, and the domain premises are the propositions that are not arguments.
  let (_, premises) ← checkPremises (fail S) bs seen op (fun _ => pure false)
    m!"an argument of the operator, an input or the cotangent" δ varying refutation
  kernelConfirms (fail S) declaration info.levelParams (← mkForallFVars (bs.push h) expected)
    (← mkLambdaFVars (bs.push h) proof)
  return { certificate := declaration, varying := S, premises := premises.toList,
           givesDerivative := strong }

open Meta DerivCheck in
/-- Check that the statement of `declaration` is the canonical proposition of an enclosure of
`operator`, `NumericalCertificate.TensorEnclosed I y` with `y` the first output of the operator's
real forward at its inputs, in any format. Every input is a distinct variable of the statement that
does not occur in the operator, every other variable is an argument of the operator, a parameter of
the format of `I`, an interval of the type of `I` or a proposition, and the propositions pass the
premise rules of the `derivative` check. -/
def checkEnclosureCert (declaration operator : Name) (positions : List Nat) : MetaM Unit := do
  let enclosed := `TorchLean.NumericalCertificate.TensorEnclosed
  unless (← getEnv).contains enclosed do
    throwError "op_cert: import TorchLean.Verify.NumericalCertificate.Enclosure to register an \
      enclosure certificate"
  let fail {α : Type} (why : MessageData) : MetaM α :=
    reject declaration m!"an enclosure certificate of {operator}" why
  unless positions.isEmpty do
    fail m!"an enclosure concerns every input, so it lists no positions"
  let real := mkConst `Real
  let instS ← realInstance (mkConst ``TorchLean.Storage [Level.zero])
  let info ← getConstInfo declaration
  forallTelescope info.type fun bs body => do
  let (op, ins, outs, outPorts) ← ruleOperator fail operator body
  let some first := outPorts.head? | fail m!"{operator} has no output"
  let (isValue, kind) ← portKind first
  unless isValue do
    fail m!"its first output is a {kind} port, not a value port"
  let rule ← realRule op ins outs
  -- The inputs: one per port of a literal list, and one family for a mapped list.
  let (inputs, tuple) ← match ← literalPorts ins with
    | some inPorts => do
      let xs ← inPorts.mapM fun port => do
        mkFreshExprMVar (← whnf (mkApp3 (mkConst ``TorchLean.Port.Carrier) real instS port))
      pure (xs, ← mkTuple xs)
    | none => do
      let xs ← mkFreshExprMVar (mkApp3 (mkConst ``TorchLean.Port.Values) real instS ins)
      pure ([xs], xs)
  let value ← mkAppM ``Prod.fst #[← mkAppM ``TorchLean.Op.Rule.forward #[rule, tuple]]
  -- `TensorEnclosed` takes the parameters of the format, the interval, the shape and the tensor.
  let enclosedConst ← mkConstWithFreshMVarLevels enclosed
  let (args, _, _) ← forallMetaTelescopeReducing (← inferType enclosedConst)
  let some interval := args[args.size - 3]? |
    throwError "op_cert: {enclosed} does not take an interval"
  let formatArgs := args.extract 0 (args.size - 3)
  unless ← isDefEq (← inferType args.back!) (← inferType value) <&&> isDefEq args.back! value do
    throwError "op_cert: {enclosed} does not take the operator's output"
  let expected := mkAppN enclosedConst args
  let refutation ← mkFreshExprMVar (mkConst ``False)
  let some true ← withHeartbeatLimit? matchHeartbeats
      (withTransparency .default (isDefEq body expected)) |
    fail m!"its statement is not `TensorEnclosed I y` with `y` the first output of the \
      operator's real forward at its inputs"
  let seen ← distinctVariables fail bs op (inputs.zipIdx.map fun (x, i) => (x, m!"input {i}"))
  let formatArgs ← formatArgs.mapM instantiateMVars
  let intervalType ← instantiateMVars (← inferType interval)
  let expected ← instantiateMVars expected
  discard <| checkPremises fail bs seen op
    (fun b => do pure (formatArgs.contains b) <||> isDefEq (← inferType b) intervalType)
    m!"an argument of the operator, an input, a parameter of the format or an interval" none
    seen.toList refutation
  kernelConfirms fail declaration info.levelParams (← mkForallFVars bs expected)
    (← mkLambdaFVars bs (mkAppN (.const declaration (info.levelParams.map .param)) bs))

/-- Register a theorem as a certificate of a registered operator. -/
syntax (name := opCertStx) "op_cert " ident ident (ppSpace num)* : attr

initialize registerBuiltinAttribute {
  name := `opCertStx
  descr := "a correctness certificate of a registered operator"
  applicationTime := .afterTypeChecking
  add := fun declaration stx _ => do
    let `(attr| op_cert $operator:ident $kind:ident $positions*) := stx |
      throwError "op_cert: expected `op_cert Op.<operator> <kind> <position>...`"
    let inputs := positions.toList.map (·.getNat)
    let env ← getEnv
    let operator ← realizeGlobalConstNoOverloadWithInfo operator
    let some (.ctorInfo info) := env.find? operator |
      throwError "op_cert: {operator} is not a registered operator"
    unless info.induct == ``TorchLean.Op do
      throwError "op_cert: {operator} is not a constructor of TorchLean.Op"
    unless certKinds.contains kind.getId do
      throwError "op_cert: the kind {kind.getId} is not one of {certKinds}"
    let info ← getConstInfo declaration
    unless wasOriginallyTheorem (← getEnv) declaration do
      throwError "op_cert: {declaration} is not a theorem"
    if kind.getId == `forward then
      let applies ← Meta.MetaM.run' <| Meta.forallTelescopeReducing info.type fun _ body => do
        let some (_, lhs, _) := body.eq? | return false
        return (lhs.find? (·.isAppOf operator)).isSome
      unless applies do
        throwError "op_cert: the statement of {declaration} is not an equation whose left side \
          applies {operator}"
    else
      let mentions := info.type.find? fun e =>
        e.isAppOf ``Op.rule? && e.getAppNumArgs > 0 &&
          e.getAppArgs.back!.getAppFn.constName? == some operator
      unless mentions.isSome do
        throwError "op_cert: the statement of {declaration} does not mention the rule of \
          {operator}"
    let inputPorts ← Meta.MetaM.run' <| Meta.forallTelescope (← getConstInfo operator).type
      fun _ body => do literalPorts (← Meta.whnf body).getAppArgs[0]!
    if let some inputPorts := inputPorts then
      for position in inputs do
        unless position < inputPorts.length do
          throwError "op_cert: {operator} has {inputPorts.length} inputs, not an input at \
            {position}"
    if kind.getId == `derivative then
      let entry ← Meta.MetaM.run' <| checkDerivCert declaration operator inputs
      modifyEnv fun env => derivExtension.addEntry env entry
    if kind.getId == `enclosure then
      Meta.MetaM.run' <| checkEnclosureCert declaration operator inputs
    modifyEnv fun env => certExtension.addEntry env
      { operator, kind := kind.getId, certificate := declaration, inputs } }

/-- The certificates registered for `operator`, in registration order. -/
def certificates (env : Environment) (operator : Name) : Array CertEntry :=
  (certExtension.getState env).filter (·.operator == operator)

/-- Print the certificates registered for an operator. -/
syntax (name := opCertsStx) "#op_certs " ident : command

/-- Elaborate `#op_certs`. -/
@[command_elab opCertsStx] def elabOpCerts : CommandElab := fun stx => do
  let `(#op_certs $operator:ident) := stx | throwUnsupportedSyntax
  let operator ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo operator
  let entries := certificates (← getEnv) operator
  if entries.isEmpty then
    logInfo m!"{operator}: no certificates"
  else
    logInfo m!"{operator}: {entries.toList.map fun e =>
      if e.inputs.isEmpty then s!"{e.kind} {e.certificate}"
      else s!"{e.kind} {e.certificate} (inputs {e.inputs})"}"

end TorchLean.Op
