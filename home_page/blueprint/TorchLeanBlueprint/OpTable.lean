import VersoManual
import TorchLeanBlueprint.OpFacts

/-!
# Operator tables read off the definitions

The `operators` code block renders a table with one row for each operator it names, a constructor
of `TorchLean.Op`. Every cell of a row renders facts that `TorchLeanBlueprint.OpFacts.facts` reads
off a definition at that constructor while the page is elaborated:

* Rule: the capability of the scalar that `Op.rule?` reads for the rule (`Op.need`), and the
  attributes at which the operator has no rule (`Op.isRuleAdmissible`).
* LibTorch: whether the LibTorch table has an entry for the operator
  (`TorchLean.LibTorch.OpKernel.ofOp`), used on NVIDIA GPUs and, in a ROCm build, on AMD GPUs.
* Kernel: whether the table of kernels TorchLean generates has an entry for the operator
  (`TorchLean.LibTorch.OpKernel.generated`).
* Gradient: the kinds of the certificates registered for the pullback at each value input
  (`TorchLean.Op.certificates`), and whether the rule has a forward mode (`Rule.jvp?`), with the
  kinds of the certificates registered for it.
* Bounds: which bound propagations have an arm for the operator: the certificate checker
  (`TorchLean.CROWN.Op.cert?`), interval propagation (`TorchLean.CROWN.Op.ibp?`) and the
  backward sweep of CROWN (`TorchLean.CROWN.Op.backwardRule`), and whether an `enclosure`
  certificate is registered for the operator.
* Roundoff: the routes of the operator that `#roundoff_coverage` analyzed, counted by outcome
  (proved, conditional, unsupported, failed), or `none` where no route was analyzed.

A cell says whether a property holds at every attribute, at none or at some, as
`TorchLeanBlueprint.OpFacts` explains, and a definition that does not reduce to a decided cell stops
the build with the operator's name.

The role `opListed` checks that the `operators` blocks of a page name every constructor and gives
their number, `opCount` gives the number of constructors, and `opCertKinds` the number of
registered certificates of each kind.
-/

namespace TorchLeanBlueprint.OpTable

open Lean Meta TorchLeanBlueprint.OpFacts

/-- The rule cell: the capabilities `Op.rule?` reads for the rule, and where there is no rule. -/
def ruleCell (f : Facts) : String :=
  if f.rule == .none then "from its node's program (`Op.customRule`)" else
  let caps := f.needs.map (·.1)
  let text :=
    if caps.isEmpty then "every scalar"
    else if caps.size == 1 && !f.needsNone then s!"`{caps[0]!}`"
    else ", ".intercalate (caps.toList.map fun cls => s!"`{cls}` at some attributes")
  if f.rule == .some then text ++ "; no rule at some attributes" else text

/-- An extent as a cell: `yes`, `no` or `at some attributes`. -/
def extentCell : Extent → String
  | .all => "yes"
  | .none => "no"
  | .some => "at some attributes"

/-- The LibTorch cell: whether the LibTorch table has an entry. -/
def cudaCell (f : Facts) : String := extentCell f.libtorch

/-- The outcomes of the roundoff routes `#roundoff_coverage` registered for an operator, with their
counts, or `none` where it registered none. -/
def roundoffCell (counts : Array (String × Nat)) : String :=
  let shown := counts.toList.filter (·.2 != 0)
  if shown.isEmpty then "none" else ", ".intercalate (shown.map fun (s, n) => s!"{s} {n}")

/-- The kinds `kinds` holds, in the order of `TorchLean.Op.certKinds`, as code. -/
def kindsText (kinds : Array Name) : String :=
  ", ".intercalate (orderedKinds kinds |>.map fun k => s!"`{k}`")

/-- `input 2`, `inputs 0 and 1`, `inputs 0, 1 and 2`. -/
def inputList (ks : List Nat) : String :=
  match ks.reverse with
  | [] => "no input"
  | [k] => s!"input {k}"
  | last :: rest => s!"inputs {", ".intercalate (rest.reverse.map toString)} and {last}"

/-- The gradient cell: the kinds of the certificates registered for the pullback at each value
input, and whether the rule has a forward mode, with the kinds registered for it. -/
def gradientCell (f : Facts) : String := Id.run do
  let kindsAt (k : Nat) : String :=
    let kinds := f.pullbackKinds k
    if kinds.isEmpty then "no certificate" else kindsText kinds
  let mut groups : Array (String × Array Nat) := #[]
  for k in [:f.values.size] do
    unless f.values[k]! do continue
    let t := kindsAt k
    match groups.findIdx? (·.1 == t) with
    | some i => groups := groups.modify i fun (t, ks) => (t, ks.push k)
    | none => groups := groups.push (t, #[k])
  let pullback := match groups.toList with
    | [] => "no value input"
    | [(t, _)] => t
    | gs => "; ".intercalate (gs.map fun (t, ks) => s!"{inputList ks.toList}: {t}")
  let tangentKinds := f.tangentKinds
  let tangent := match f.jvp with
    | .all => "forward mode"
    | .some => "forward mode at some attributes"
    | .none => ""
  if f.jvp == .none then return pullback
  let kinds := if tangentKinds.isEmpty then "" else s!" ({kindsText tangentKinds})"
  return s!"{pullback}; {tangent}{kinds}"

/-- The bounds cell: the bound propagations with an arm for the operator, then `enclosure` when an
`enclosure` certificate is registered for it. -/
def boundsCell (f : Facts) : String :=
  let arms := [("checker", f.checker), ("IBP", f.ibp), ("CROWN", f.crown)]
  let out := arms.filterMap fun (label, has) => if has then some label else none
  let cell := if out.isEmpty then "none" else ", ".intercalate out
  if f.enclosed then s!"{cell}; `enclosure`" else cell

/-- The cells of the row of the operator `c`: its name, rule, LibTorch entry, generated kernel,
gradient, bounds and roundoff routes. -/
def row (c : Name) : MetaM (Array String) := do
  let f ← facts c
  let x ← extras c
  return #[s!"`{c.getString!}`", ruleCell f, cudaCell f, extentCell x.generated, gradientCell f,
    boundsCell f, roundoffCell (← roundoffCounts c)]

/-- The operators the `operators` blocks of the page have listed. -/
initialize listedExt : EnvExtension (Array Name) ← registerEnvExtension (pure #[])

end TorchLeanBlueprint.OpTable

open Lean
open Verso Doc Elab ArgParse
open Verso.Genre Manual

namespace TorchLeanBlueprint.OpTable

/-- `text` as inlines, a span between backquotes as code. -/
def cellInlines (text : String) : Array (Verso.Doc.Inline Manual) := Id.run do
  let mut out : Array (Verso.Doc.Inline Manual) := #[]
  let mut code := false
  for s in text.splitOn "`" do
    unless s.isEmpty do out := out.push (if code then .code s else .text s)
    code := !code
  return out

/-- The header of an operator table. -/
def header : Array String :=
  #["Operator", "Rule", "LibTorch", "Kernel", "Gradient", "Bounds", "Roundoff"]

/-- The operator table with the rows `rows`, as the `table` directive renders a table. -/
def operatorTable (rows : Array (Array String)) : Verso.Doc.Block Manual :=
  let cell (text : String) : Verso.Doc.ListItem (Verso.Doc.Block Manual) :=
    ⟨#[.para (cellInlines text)]⟩
  .other (Block.table header.size true none none) #[.ul ((#[header] ++ rows).flatten.map cell)]

end TorchLeanBlueprint.OpTable

open TorchLeanBlueprint.OpFacts TorchLeanBlueprint.OpTable

/-- A table with a row for each operator the block names, by constructor of `TorchLean.Op`,
separated by spaces or lines. -/
@[code_block_expander operators]
def operators : CodeBlockExpander
  | args, str => do
    ArgParse.run .done args
    let ctors ← opCtors
    let mut rows := #[]
    for word in str.getVersoCodeBlock.splitToList Char.isWhitespace do
      if word.isEmpty then continue
      let c := ``TorchLean.Op ++ word.toName
      unless ctors.contains c do throwErrorAt str "`{word}` is not an operator of `TorchLean.Op`"
      if (listedExt.getState (← getEnv)).contains c then
        throwErrorAt str "`{word}` is listed twice on this page"
      modifyEnv (listedExt.modifyState · (·.push c))
      rows := rows.push (← row c)
    pure #[← ``(operatorTable $(quote rows))]

/-- `{opCount}[]`: the number of operators of `TorchLean.Op`. -/
@[role_expander opCount]
def opCount : RoleExpander
  | args, _ => do
    ArgParse.run .done args
    pure #[← ``(Verso.Doc.Inline.text $(quote (toString (← opCtors).length)))]

/-- `{opListed}[]`: the number of operators of `TorchLean.Op`, after a check that the `operators`
blocks above it on the page name every one. -/
@[role_expander opListed]
def opListed : RoleExpander
  | args, _ => do
    ArgParse.run .done args
    let listed := listedExt.getState (← getEnv)
    let ctors ← opCtors
    let missing := (ctors.filter (!listed.contains ·)).map (·.getString!)
    unless missing.isEmpty do
      throwError "the operator tables of this page omit {", ".intercalate missing}"
    pure #[← ``(Verso.Doc.Inline.text $(quote (toString ctors.length)))]

/-- `{opCertKinds}[]`: the number of registered certificates of each kind, in the order of
`TorchLean.Op.certKinds`. -/
@[role_expander opCertKinds]
def opCertKinds : RoleExpander
  | args, _ => do
    ArgParse.run .done args
    let entries := TorchLean.Op.certExtension.getState (← getEnv)
    let counts := TorchLean.Op.certKinds.map fun k =>
      (toString (entries.filter (·.kind == k)).size, k.toString)
    let mut out := #[]
    let mut i := 0
    for (n, k) in counts do
      if i > 0 then
        let sep := if i + 1 == counts.length then " and " else ", "
        out := out.push (← ``(Verso.Doc.Inline.text $(quote sep)))
      out := out.push (← ``(Verso.Doc.Inline.text $(quote (n ++ " "))))
      out := out.push (← ``(Verso.Doc.Inline.code $(quote k)))
      i := i + 1
    pure out
