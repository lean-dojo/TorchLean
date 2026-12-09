/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Boundary.Json
public import TorchLeanTest.Harness

/-!
# JSON naturals under each policy, and repeated keys

`run` reads the same JSON values under three policies of `TorchLean.Json.nat`: the default one of
artifacts, which reads every number whose value is a natural number; the one of the example
certificates, which reads a number without decimal places or a decimal string; and
`RL.Boundary.naturalPolicy`, which reads the naturals below `2^64` that binary64 represents exactly
from rollout JSON that an external process writes. `3.0`, `"3"`, `2^53 + 1` and the largest
`UInt64` separate the three. It checks `Json.binary64Exact` against the bits of `Float.ofNat`
around `2^53`, `2^64` and `2^1024`, and that Lean's `Json.parse`, which `TorchLean.Json.readFile`
and the RL clients use, rejects an object that repeats a key, at the top level and nested, where
Lean 4.35 kept the last value.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
open TorchLeanTest.Harness (expect)
namespace Interop.RL

/-- Whether `Float.ofNat value` is `value`, read from its bits: a finite positive binary64 value
with biased exponent `e` and fraction `f` is `(2^52 + f) * 2^(e - 1075)`. -/
def floatHolds (value : Nat) : Bool :=
  let bits := (Float.ofNat value).toBits.toNat
  let exponent := bits / 2 ^ 52 % 2 ^ 11
  let significand := 2 ^ 52 + bits % 2 ^ 52
  if value = 0 then bits == 0
  else if exponent = 0 || exponent = 2047 then false
  else if exponent ≥ 1075 then significand * 2 ^ (exponent - 1075) == value
  else significand % 2 ^ (1075 - exponent) == 0 && significand / 2 ^ (1075 - exponent) == value

/-- `Json.binary64Exact` holds exactly where `Float.ofNat` keeps the value, around the end of the
53-bit integers, the `UInt64` range and the binary64 range. -/
def checkBinary64Exact : IO Unit := do
  for value in [0, 1, 3, 2 ^ 53 - 1, 2 ^ 53, 2 ^ 53 + 1, 2 ^ 53 + 2, 2 ^ 64 - 2048, 2 ^ 64 - 1,
      2 ^ 64, 2 ^ 64 + 1, 3 * 2 ^ 1000, (2 ^ 53 - 1) * 2 ^ 971, 2 ^ 1023 + 1, 2 ^ 1024 - 1,
      2 ^ 1024] do
    expect s!"binary64Exact {value}" (Json.binary64Exact value == floatHolds value)

/-- The policies of artifacts, example certificates and rollouts, each with the JSON texts it reads
and the naturals they read as, and the texts it rejects. -/
def policies : List (String × Json.NatPolicy × List (String × Nat) × List String) :=
  [("artifact", {},
      [("3", 3), ("3.0", 3), ("1e3", 1000), ("9007199254740993", 2 ^ 53 + 1),
        ("18446744073709551615", 2 ^ 64 - 1), ("18446744073709551616", 2 ^ 64)],
      ["\"3\"", "1.5", "-1", "1e-400", "-1e-400", "1.00000000000000001", "null"]),
    ("certificate", { decimalPlaces := false, digitString := true },
      [("3", 3), ("\"3\"", 3), ("1e3", 1000), ("9007199254740993", 2 ^ 53 + 1),
        ("18446744073709551615", 2 ^ 64 - 1)],
      ["3.0", "1.00", "1.5", "-1", "\"-3\"", "\"3.0\""]),
    ("rollout", TorchLean.RL.Boundary.naturalPolicy,
      [("0", 0), ("3", 3), ("3.0", 3), ("1.00", 1), ("1e3", 1000), ("9007199254740992", 2 ^ 53),
        ("18446744073709549568", 2 ^ 64 - 2048)],
      ["\"3\"", "1.5", "1.00000000000000001", "9007199254740993", "18446744073709551615",
        "18446744073709551616", "-1", "-1e-400", "1e-400"])]

/-- Each policy reads its accepted texts as their naturals and rejects the others, naming what it
expected. -/
def checkNatPolicies : IO Unit := do
  for (name, policy, accepted, refused) in policies do
    for (source, expected) in accepted do
      let json ← IO.ofExcept (Lean.Json.parse source)
      expect s!"{name} policy reads {source}"
        (match Json.nat "natural JSON" json policy with
          | .ok n => n == expected
          | .error _ => false)
    for source in refused do
      let json ← IO.ofExcept (Lean.Json.parse source)
      expect s!"{name} policy refuses {source}"
        (match Json.nat "natural JSON" json policy with
          | .ok _ => false
          | .error e => e == s!"JSON: natural JSON: expected {policy.describe}, got {json}")
  expect "the rollout policy names its values"
    (TorchLean.RL.Boundary.naturalPolicy.describe ==
      "natural number below 18446744073709551616 that binary64 represents exactly")

/-- An object that repeats a key does not parse, so no reader picks one of the two values. -/
def checkRepeatedKey : IO Unit := do
  for source in [r#"{"action": 1, "action": 2}"#, r#"{"step": {"reward": 0, "reward": 1}}"#] do
    match Lean.Json.parse source with
    | .ok json => throw <| IO.userError s!"JSON with a repeated key parsed as {json.compress}"
    | .error _ => pure ()

/-- Run the natural-number policy and repeated key checks. -/
def run : IO Unit := do
  checkBinary64Exact
  checkNatPolicies
  checkRepeatedKey
  IO.println "rl_check: ok"

end Interop.RL
end TorchLeanTest
