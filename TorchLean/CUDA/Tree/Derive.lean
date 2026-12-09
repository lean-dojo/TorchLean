/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Tree.Sig
public import FloatLib.Util.Declaration
public meta import TorchLean.CUDA.Tree.Sig
public meta import Lean.Compiler.NameMangling
public meta import Lean.Elab.Deriving.Basic

/-!
# Deriving `Sig.Inductive`

We provide a deriving handler for `Sig.Inductive`. With `TorchLean.Kernel` open, writing
`deriving Sig.Inductive` after an inductive type `Foo`, or `deriving instance Sig.Inductive for Foo`
later on, adds three declarations.

* `Foo.sig : Sig` is an abbreviation with one sort. Constructor `i` of `Foo` becomes constructor `i`
  of the signature and keeps its fields in order. A field of the scalar type becomes `.scalar`, a
  field of type `UInt64` becomes `.index`, a field of type `Foo ..` becomes `.child 0` and a field
  of type `List (Foo ..)` becomes `.list 0`.
* `Foo.sigSize` counts the constructors in a tree. It is the size measure of the instance.
* `Foo.instSigInductive` is an instance of `Sig.Inductive Foo.sig α (fun _ => Foo ..)`, where `α`
  is the scalar type.

The scalar type comes from the fields whose type is not `UInt64`, `Foo ..` or `List (Foo ..)`. If
one of them has a parameter of `Foo` as its type, the scalar type is that parameter. Otherwise it is
the type of the first of them, and it is `Unit` when there are none. Every other such field must
have the scalar type, and the handler reports the first field that does not. Recursive fields must
apply `Foo` to its own parameters in order. Other shapes, such as `Option Foo`, `Array Foo` or a
field whose type depends on earlier fields, are rejected with an error that names the field.

The handler also accepts a mutual block `A`, `B`, ... of such types. It then makes one signature
`A.sig`, named after the first type of the block, with one sort per type in the order of the block.
The constructors of all types are numbered in that order, and a field of type `B ..` or
`List (B ..)` refers to the sort of `B`. The family of types is the abbreviation `A.SigFamily`, so
the instance `A.instSigInductive` has type `Sig.Inductive A.sig α A.SigFamily`. The family looks up
the type of a sort in the list `[A .., B .., ...]`. Each type `B` of the block gets its own size
function `B.sigSize`.

Unification cannot find the signature from a tree or a sort, so we name it in both directions. For
one type we write `Arena.encode (σ := Foo.sig) (T := fun _ => Foo ..) (s := 0) t` to encode and
`a.decode (σ := Foo.sig) (fun _ => Foo ..) 0` to decode. For a mutual block we write
`Arena.encode (σ := A.sig) (T := A.SigFamily) (s := j) t` and
`a.decode (σ := A.sig) A.SigFamily j`.

A universe polymorphic type gets its instance at `Type`, which is where `Sig.Inductive` lives. When
`Foo` is private, the other declarations are private and the signature is public: the compiler
checks in a module that the generated code has the same types in the public view, and these types
unfold the signature. Two modules may declare private types of the same name, and a third may
import both, so the public signature of a private `Foo` in the module `M` is named after both,
`Foo._sig_M` with the module's name mangled as the compiler mangles it, and we write that name
where `Foo.sig` names the signature of a public type. In a module we may also write
`deriving @[expose] Sig.Inductive`.

Indexed families and types without constructors are not supported. Setting the option
`trace.Elab.Deriving` shows the commands that the handler elaborates.
-/

public meta section

namespace TorchLean.Tree.Elab

open Lean Meta Elab Term Command
open FloatLib.Floats.ExecFloat (generatedDoc)

/-- An identifier that declares exactly the full name `n` in the root namespace, where
`deriveInductive` builds and elaborates the commands. We drop the prefix of a private name
here, since the modifier from `visibilityOf?` adds it back. -/
def declIdent (n : Name) : Ident :=
  mkIdent (privateToUserName n)

/-- A constructor of a block of `n` types: the constructor `Ctor n` of the signature, with the
sort that it builds and the kinds of its fields, and the name of the Lean constructor. -/
structure NamedCtor (n : Nat) extends Ctor n where
  /-- The full name of the constructor. -/
  name : Name

/-- A block of inductive types whose fields have all been checked. -/
structure MutualBlock where
  /-- The types of the block, in order. -/
  types : Array Name
  /-- The names of the parameters, as used in the generated commands. -/
  params : Array Name
  /-- The scalar type, as a term over the parameters. -/
  scalar : Term
  /-- The constructors of all types of the block, in order. -/
  ctors : Array (NamedCtor types.size)

/-- The sort of `e` if `e` is a type of the block applied to the parameters `ps`. -/
def analyze.fieldSort? (types : Array Name) (ps : Array Expr) (e : Expr) :
    Option (Fin types.size) :=
  match e.getAppFn with
  | .const n _ => if e.getAppArgs == ps then types.findFinIdx? (· == n) else none
  | _ => none

/-- The kind of a field of type `ty`, or `none` when the field has to hold a scalar. -/
def analyze.fieldKind? (types : Array Name) (ps : Array Expr) (ty : Expr) :
    Option (FieldKind types.size) :=
  if let some s := analyze.fieldSort? types ps ty then some (.child s)
  else if ty.isAppOfArity ``List 1 then (analyze.fieldSort? types ps ty.appArg!).map .list
  else if ty.isConstOf ``UInt64 then some .index
  else none

/-- Check the block of `declName`, compute the shapes of all fields and find the scalar type. -/
def analyze (declName : Name) : TermElabM MutualBlock := do
  let indVal ← getConstInfoInduct declName
  let pre := m!"cannot derive `Sig.Inductive` for `{.ofConstName declName}`"
  let types := indVal.all.toArray
  let allowed := if let #[t] := types then
      m!"Every field must have the scalar type, `UInt64`, `{.ofConstName t} ..` or \
        `List ({.ofConstName t} ..)`, where `..` are the parameters of `{.ofConstName t}` in order."
    else
      m!"Every field must have the scalar type, `UInt64`, `T ..` or `List (T ..)` for a type `T` \
        of the block {.andList (types.toList.map fun t => m!"`{.ofConstName t}`")}, where `..` are \
        the parameters in order."
  let us := indVal.levelParams.map fun _ => Level.zero
  for t in types do
    let v ← getConstInfoInduct t
    unless v.numIndices == 0 do
      throwError "{pre}: `{.ofConstName t}` is an indexed family"
    if v.ctors.isEmpty then
      throwError "{pre}: `{.ofConstName t}` has no constructors"
  let indType := indVal.type.instantiateLevelParams indVal.levelParams us
  forallBoundedTelescope indType indVal.numParams fun ps _ => do
    let mut ctors : Array (NamedCtor types.size) := #[]
    let mut scalars : Array (Expr × MessageData) := #[]
    for sort in List.finRange types.size do
      for c in (← getConstInfoInduct types[sort]).ctors do
        let cv ← getConstInfoCtor c
        let cty ← instantiateForall (cv.type.instantiateLevelParams cv.levelParams us) ps
        let (fields, found) ← forallBoundedTelescope cty cv.numFields fun xs _ => do
          let mut fields : Array (FieldKind types.size) := #[]
          let mut found := #[]
          for x in xs do
            let ty := (← inferType x).cleanupAnnotations
            let what := m!"field `{← x.fvarId!.getUserName}` of constructor `{.ofConstName c}`"
            if ty.hasAnyFVar fun v => xs.contains (.fvar v) then
              throwError "{pre}: the type of {what} depends on earlier fields"
            if let some k := analyze.fieldKind? types ps ty then
              fields := fields.push k
            else if (ty.find? fun e => e.isConst && types.contains e.constName!).isSome then
              throwError "{pre}: {what} has type{indentExpr ty}\nwhich is not supported. {allowed}"
            else if !(← isDefEq (← inferType ty) (mkSort Level.one)) then
              throwError "{pre}: {what} has type{indentExpr ty}\nwhich is not in `Type`"
            else
              fields := fields.push .scalar
              found := found.push (ty, what)
          return (fields, found)
        ctors := ctors.push { name := c, sort, fields := fields.toList }
        scalars := scalars ++ found
    let pick := (scalars.find? fun (ty, _) => ps.contains ty) <|> scalars[0]?
    let scalar ← match pick with
      | none => pure (mkConst ``Unit)
      | some (α, src) => do
        for (ty, what) in scalars do
          unless (← isDefEq ty α) do
            let hint :=
              if ty.isConstOf ``Nat then m!" Index fields must have type `UInt64`." else m!""
            throwError "{pre}: {what} has type{indentExpr ty}\nbut the scalar type is\
              {indentExpr α}\nas set by {src}. {allowed}{hint}"
        pure α
    let mut params := #[]
    for p in ps do
      params := params.push (← p.fvarId!.getUserName)
    let scalarStx : Term ← match ps.findIdx? (· == scalar), scalar with
      | some i, _ => pure (mkIdent params[i]!)
      | none, .const n _ => pure (mkCIdent n)
      | none, e => withOptions (·.setBool `pp.sanitizeNames false) (PrettyPrinter.delab e)
    return { types, params, scalar := scalarStx, ctors }

/-- The modifier `private` if the name `n` is private, so that the generated declaration `n` is
private exactly when the type that it is named after is private. -/
def visibilityOf? (n : Name) : Option (TSyntax ``Parser.Command.visibility) :=
  if isPrivateName n then some ⟨mkNode ``Parser.Command.private #[mkAtom "private"]⟩ else none

/-- Implicit binders `{p}` for the parameters of the block. Unification finds their types. -/
def mkBinders (b : MutualBlock) : TermElabM (Array (TSyntax ``Parser.Term.bracketedBinder)) :=
  b.params.mapM fun n => do
    let stx ← `(Lean.Parser.Term.bracketedBinderF| {$(mkIdent n)})
    return ⟨stx.raw⟩

/-- The sort `j` as a term. A block with one type uses a numeral, a mutual block uses `Fin.mk`. -/
def sortTerm (b : MutualBlock) (j : Fin b.types.size) : TermElabM Term :=
  if b.types.size == 1 then `($(quote j.val)) else `(⟨$(quote j.val), by decide⟩)

/-- The field kind `k` as a term of the signature. -/
def deriveInductive.commands.signature.fieldTerm (b : MutualBlock)
    (k : FieldKind b.types.size) : TermElabM Term :=
  match k with
  | .scalar => `(.scalar)
  | .index => `(.index)
  | .child s => do `(.child $(← sortTerm b s))
  | .list s => do `(.list $(← sortTerm b s))

/-- Fresh variables for the fields of constructor `c`. -/
def fieldVars {n : Nat} (c : NamedCtor n) : TermElabM (Array Ident) :=
  c.fields.toArray.mapM fun _ => return mkIdent (← mkFreshUserName `a)

/-- The term `@C _ .. _ a₁ .. aₙ`, which serves both as a pattern and as an application. -/
def ctorApp (b : MutualBlock) (c : NamedCtor b.types.size) (vars : Array Ident) :
    TermElabM Term := do
  let holes ← b.params.mapM fun _ => `(_)
  `(@$(mkCIdent c.name) $holes* $vars*)

/-- The nested pair `(a₁, .., aₙ, ())` that holds the fields of a layer. -/
def fieldTuple (vars : Array Ident) : TermElabM Term := do
  vars.foldrM (fun v acc => `(($v, $acc))) (← `(()))

/-- The match alternative `| p₁, .., pₙ => rhs`. -/
def mkAlt (pats : Array Term) (rhs : Term) : TermElabM (TSyntax ``Parser.Term.matchAlt) :=
  `(Lean.Parser.Term.matchAltExpr| | $pats,* => $rhs)

/-- The name of the size function of the type `t`. -/
def sizeName (t : Name) : Name := t ++ `sigSize

/-- The name of the signature of the block, which is public: `Foo.sig` for a public first type
`Foo`, and `Foo._sig_M` for a private one, with `M` the mangled name of the module that declares
it, read from its private name, so that two modules that declare private types of the same name
give their signatures different names. -/
def signatureName (b : MutualBlock) : Name :=
  let base := b.types[0]!
  match privatePrefix? base with
  | some (.num header _) =>
    .str (privateToUserName base)
      ("_sig_" ++ (header.replacePrefix privateHeader .anonymous).mangle "")
  | _ => base ++ `sig

/-- The command that defines the signature of the block. The signature is public even when the
types are private, because the compiler checks in a module that other modules see the same types
for the generated code, and these types unfold the signature. -/
def deriveInductive.commands.signature (b : MutualBlock) : TermElabM Command := do
  let base := b.types[0]!
  let ctors ← b.ctors.mapM fun c => do
    let fs ← c.fields.toArray.mapM (deriveInductive.commands.signature.fieldTerm b)
    `(⟨$(← sortTerm b c.sort), [$fs,*]⟩)
  let sig := signatureName b
  let doc := s!"The signature of `{privateToUserName base}`, made by `deriving Sig.Inductive`."
  `(command|
    $(generatedDoc doc):docComment $(⟨mkNode ``Parser.Command.public #[mkAtom "public"]⟩):visibility
    abbrev $(declIdent sig) : $(mkCIdent ``Sig) :=
      { sorts := $(quote b.types.size), ctors := [$ctors,*] })

/-- The commands that define the size functions of the types of the block. -/
def deriveInductive.commands.sizes (b : MutualBlock) : TermElabM (Array Command) := do
  let binders ← mkBinders b
  let ps := b.params.map mkIdent
  -- A recursive call refers to the function that is being defined by its name without the
  -- private prefix, since that is the name under which the elaborator finds it.
  let recIdent (s : Fin b.types.size) : Ident :=
    mkIdent (privateToUserName (sizeName b.types[s]))
  let mut defs := #[]
  for sort in List.finRange b.types.size do
    let ty := b.types[sort]
    let mut alts := #[]
    for c in b.ctors do
      if c.sort == sort then
        let vars ← fieldVars c
        let mut body ← `(1)
        for v in vars, sh in c.fields do
          match sh with
          | .child s => body ← `($body + $(recIdent s) $v)
          | .list s => body ← `($body + (List.map (fun x => $(recIdent s) x) $v).sum)
          | _ => pure ()
        alts := alts.push (← mkAlt #[← ctorApp b c vars] body)
    let doc := s!"The number of constructors in a tree of type `{privateToUserName ty}`, made by \
      `deriving Sig.Inductive`."
    defs := defs.push (← `(command|
      $(generatedDoc doc):docComment $[$(visibilityOf? (sizeName ty)):visibility]?
      def $(declIdent (sizeName ty)) $binders:bracketedBinder*
          (t : @$(mkCIdent ty) $ps*) : Nat :=
        match t with $alts:matchAlt*))
  if b.types.size == 1 then return defs
  return #[← `(mutual $defs* end)]

/-- The tactic that rewrites the children of a layer and the size of a tree into sums. -/
def mkSimpTac (b : MutualBlock) : TermElabM (TSyntax `tactic) := do
  let names := #[``Layer.children, ``FieldKind.Args.children, signatureName b, ``Fin.getElem_fin,
    ``List.getElem_cons_succ, ``List.getElem_cons_zero, ``List.map_cons, ``List.map_nil,
    ``List.map_append, ``List.map_map, ``List.sum_cons, ``List.sum_nil, ``List.sum_append,
    ``Function.comp_def] ++ b.types.map sizeName ++
    (if b.types.size == 1 then #[] else #[b.types[0]! ++ `SigFamily])
  let lemmas ← names.mapM fun n => `(Parser.Tactic.simpLemma| $(mkCIdent n):term)
  `(tactic| simp only [$lemmas,*])

/-- The instance command for a block with a single type. -/
def deriveInductive.commands.instanceCommand (b : MutualBlock) : TermElabM Command := do
  let ty := b.types[0]!
  let binders ← mkBinders b
  let ps := b.params.map mkIdent
  let mut viewAlts := #[]
  let mut mkAlts := #[]
  let mut i := 0
  for c in b.ctors do
    let vars ← fieldVars c
    let app ← ctorApp b c vars
    let tup ← fieldTuple vars
    viewAlts := viewAlts.push
      (← mkAlt #[app] (← `(⟨⟨$(quote i), by decide⟩, Subsingleton.elim _ _, $tup⟩)))
    mkAlts := mkAlts.push (← mkAlt #[← `(⟨⟨$(quote i), _⟩, _, $tup⟩)] app)
    i := i + 1
  let simpTac ← mkSimpTac b
  let sig := signatureName b
  let doc := s!"The `Sig.Inductive` instance of `{privateToUserName ty}`, made by \
    `deriving Sig.Inductive`."
  `(command|
    $(generatedDoc doc):docComment $[$(visibilityOf? (ty ++ `instSigInductive)):visibility]?
    instance $(declIdent (ty ++ `instSigInductive)):ident $binders:bracketedBinder* :
        $(mkCIdent ``Sig.Inductive) $(mkCIdent sig) $(b.scalar)
          (fun _ => @$(mkCIdent ty) $ps*) where
      view t := match t with $viewAlts:matchAlt*
      mk l := match l with $mkAlts:matchAlt*
      mk_view t := by cases t <;> rfl
      size t := $(mkCIdent (sizeName ty)) t
      size_lt t := by cases t <;> $simpTac <;> omega)

/-- The commands for the family of types and the instance of a mutual block. -/
def deriveInductive.commands.mutualCommands (b : MutualBlock) : TermElabM (Array Command) := do
  let base := b.types[0]!
  let binders ← mkBinders b
  let ps := b.params.map mkIdent
  let fam := base ++ `SigFamily
  let mut mvAlts := #[]
  let mut sizeAlts := #[]
  let mut ltAlts := #[]
  let simpTac ← mkSimpTac b
  let sig := signatureName b
  let mut j := 0
  for ty in b.types do
    let pats := #[← `(⟨$(quote j), _⟩), ← `(t)]
    mvAlts := mvAlts.push (← mkAlt pats (← `(by cases t <;> rfl)))
    sizeAlts := sizeAlts.push (← mkAlt pats (← `($(mkCIdent (sizeName ty)) t)))
    ltAlts := ltAlts.push (← mkAlt pats (← `(by cases t <;> $simpTac <;> omega)))
    j := j + 1
  let mut viewAlts := #[]
  let mut mkAlts := #[]
  let mut i := 0
  for c in b.ctors do
    let vars ← fieldVars c
    let app ← ctorApp b c vars
    let tup ← fieldTuple vars
    let rhs ← `(⟨⟨$(quote i), by decide⟩, rfl, $tup⟩)
    viewAlts := viewAlts.push (← mkAlt #[← `(⟨$(quote c.sort.val), _⟩), app] rhs)
    mkAlts := mkAlts.push (← mkAlt #[← `(_), ← `(⟨⟨$(quote i), _⟩, rfl, $tup⟩)] app)
    i := i + 1
  let tys ← b.types.mapM fun ty => `(@$(mkCIdent ty) $ps*)
  let user := privateToUserName base
  let famDoc := s!"The types of the block of `{user}`, indexed by the sorts of `{user}.sig`."
  let famCmd ← `(command|
    $(generatedDoc famDoc):docComment $[$(visibilityOf? fam):visibility]?
    abbrev $(declIdent fam) $binders:bracketedBinder* :=
      fun (s : Fin $(quote b.types.size)) => ([$tys,*][s.val]'s.isLt : Type))
  let instDoc := s!"The `Sig.Inductive` instance of the block of `{user}`, made by \
    `deriving Sig.Inductive`."
  let instCmd ← `(command|
    $(generatedDoc instDoc):docComment $[$(visibilityOf? (base ++ `instSigInductive)):visibility]?
    instance $(declIdent (base ++ `instSigInductive)):ident $binders:bracketedBinder* :
        $(mkCIdent ``Sig.Inductive) $(mkCIdent sig) $(b.scalar)
          (@$(mkCIdent fam) $ps*) where
      view {s} t := match s, t with $viewAlts:matchAlt*
      mk {s} l := match s, l with $mkAlts:matchAlt*
      mk_view {s} t := match s, t with $mvAlts:matchAlt*
      size {s} t := match s, t with $sizeAlts:matchAlt*
      size_lt {s} t := match s, t with $ltAlts:matchAlt*)
  return #[famCmd, instCmd]

/-- The commands that `deriving Sig.Inductive` elaborates for the block of `declName`. -/
def deriveInductive.commands (declName : Name) : TermElabM (Array Command) := do
  let b ← analyze declName
  let sig ← deriveInductive.commands.signature b
  let sizes ← deriveInductive.commands.sizes b
  if b.types.size == 1 then
    return #[sig] ++ sizes ++ #[← deriveInductive.commands.instanceCommand b]
  let rest ← deriveInductive.commands.mutualCommands b
  return #[sig, rest[0]!] ++ sizes ++ #[rest[1]!]

/-- The deriving handler for `Sig.Inductive`. It treats each mutual block among `declNames` once,
and builds and elaborates its commands in the root namespace, with the other settings of the
current scope, so that the generated declarations have the full names of `declIdent` in any
namespace. -/
def deriveInductive (declNames : Array Name) : CommandElabM Bool := do
  let mut seen : Array Name := #[]
  for declName in declNames do
    unless seen.contains declName do
      let indVal ← getConstInfoInduct declName
      seen := seen ++ indVal.all.toArray
      withScope (fun scope => { scope with currNamespace := .anonymous }) do
        let cmds ← liftTermElabM (deriveInductive.commands declName)
        trace[Elab.Deriving] "{cmds}"
        withEnableInfoTree false do
          elabCommand (mkNullNode cmds)
  return true

initialize registerDerivingHandler ``Sig.Inductive deriveInductive

end TorchLean.Tree.Elab

end
