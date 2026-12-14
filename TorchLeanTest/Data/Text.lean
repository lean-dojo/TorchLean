/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Parser
public import TorchLean.NN.Data.Image
public import TorchLean.NN.Data.CSV
public import TorchLean.NN.Text.Tokenizer
public import TorchLean.NN.Text.GPT2BPE
public import TorchLeanExamples.Verification.ODE.TextCursor
public import TorchLeanTest.Harness

/-!
# Text data boundaries

Regression checks for the one decimal parser and its users (CSV cells, CLI float flags and
certificate numbers), the CSV final newline and the PPM writer. The decimal parser rounds once,
keeps the sign of `-0` and rejects `_` separators. A newline-terminated CSV file has no empty last
row. A PPM with a NaN channel is never written, and its bytes round to nearest. A certificate
number is read as the pair of its roundings toward $-\infty$ and $+\infty$. Evenly spaced
language-model windows span the whole corpus. The escapes of GPT-2's `vocab.json` reader decode
through its public helpers `parseJsonStringAt.parseHex4?.hexVal?` and
`parseJsonStringAt.combineSurrogate`, which are `Text.Unicode`'s decoder.
-/

@[expose] public section

namespace TorchLeanTest.Data.Text
open TorchLean
open TorchLeanTest.Harness (expect)

/-- The decimal parser's value, or `none` on a rejected string. -/
def decimal? (text : String) : Option Float :=
  (Data.parseFloatString "test" text).toOption

/-- The bits of an accepted decimal, or a sentinel that matches no `Float`. -/
def decimalBits (text : String) : Option UInt64 :=
  (decimal? text).map Float.toBits

/-- Check the decimal parser and its three users. -/
def checkDecimal : IO Unit := do
  expect "03.30142 rounds once" (decimalBits "03.30142" == some (3.30142 : Float).toBits)
  expect "0.1 rounds once" (decimalBits "0.1" == some (0.1 : Float).toBits)
  expect "1e-3 parses" (decimalBits "1e-3" == some (0.001 : Float).toBits)
  expect "-0 keeps its sign" (decimalBits "-0" == some (-0.0 : Float).toBits)
  expect "1. parses" (decimalBits "1." == some (1.0 : Float).toBits)
  expect "0.5_5 is rejected" (decimal? "0.5_5").isNone
  expect "1e999 is rejected" (decimal? "1e999").isNone
  expect "nan is rejected" (decimal? "nan").isNone
  expect "CLI float flag rounds once"
    ((CLI.parseFloatLit? "03.30142").map Float.toBits ==
      some (3.30142 : Float).toBits)
  let cursor : TorchLeanExamples.Verification.ODE.TextCursor := ⟨"3.30142)", 0⟩
  match TorchLeanExamples.Verification.ODE.TextCursor.parseFloatBounds cursor with
  | .ok ((lo, hi), rest) =>
      expect "certificate number rounds down and up"
        (lo.toBits == 0x400A694EE392E1EF && hi.toBits == 0x400A694EE392E1F0 &&
          rest.position.byteIdx == 7)
  | .error message => throw (IO.userError s!"certificate number: {message}")

/-- A final newline ends the last row rather than starting an empty one. -/
def checkCSV (fixtureDirectory : System.FilePath) : IO Unit := do
  let path := fixtureDirectory / "fixapi_rows.csv"
  IO.FS.writeFile path "1,2\n3,4\n"
  match ← Data.CSV.read path { allowEmptyLines := false } with
  | .ok rows => expect "newline-terminated CSV has two rows" (rows.size == 2)
  | .error message => throw (IO.userError s!"newline-terminated CSV: {message}")
  IO.FS.writeFile path "1,2\n\n3,4\n"
  match ← Data.CSV.read path { allowEmptyLines := false } with
  | .ok _ => throw (IO.userError "CSV accepted a blank line with allowEmptyLines := false")
  | .error _ => pure ()

/-- A NaN channel leaves no file behind, and bytes round to nearest. -/
def checkPPM (fixtureDirectory : System.FilePath) : IO Unit := do
  let path := fixtureDirectory / "fixapi_image.ppm"
  if ← path.pathExists then IO.FS.removeFile path
  let nan : Float := 0.0 / 0.0
  let bad : Tensor Float [1, 3, 1, 2] :=
    (Tensor.ofFn fun i : Fin 6 => if i.val == 5 then nan else 0.5).reshape [1, 3, 1, 2]
      (by decide)
  let rejected ← try
      Data.Image.writeFirstPPM path bad
      pure false
    catch _ => pure true
  expect "a NaN channel is rejected" rejected
  expect "a rejected image leaves no file" !(← path.pathExists)
  let good : Tensor Float [1, 3, 1, 1] :=
    (Tensor.ofFn fun i : Fin 3 => if i.val == 0 then 0.5 else if i.val == 1 then 0.9999 else 1.0)
      |>.reshape [1, 3, 1, 1] (by decide)
  Data.Image.writeFirstPPM path good
  let text ← IO.FS.readFile path
  expect s!"bytes round to nearest, got {text}" (text == "P3\n1 1\n255\n128 255 255\n")

/-- The starts of `TorchLean.Text.Corpus.evenlySpacedOffsets`, as a list. -/
def corpusStarts (tokenCount sequenceLength windowCount : Nat) : List Nat :=
  let starts := TorchLean.Text.Corpus.evenlySpacedOffsets tokenCount sequenceLength windowCount
  (List.finRange windowCount).map starts.getScalar

/-- Evenly spaced windows span the corpus: a hundred windows over the 199 usable starts of 201
tokens start at `0` and at every second token from `1` to `197`, where a floored stride of one
started them at `0` to `99` only, and the sixteen windows of the 64 bytes of `abcd` repeated at
length 4 are 3 or 4 starts apart, four at each byte. One window starts at `0`, and five windows
over three starts share them in order. -/
def checkCorpusWindows : IO Unit := do
  expect "100 windows over 199 starts"
    (corpusStarts 201 2 100 == 0 :: (List.range 99).map (2 * · + 1))
  expect "16 windows over 60 starts"
    (corpusStarts 64 4 16 == [0, 3, 7, 11, 15, 18, 22, 26, 30, 33, 37, 41, 45, 48, 52, 56])
  expect "one window" (corpusStarts 201 2 1 == [0])
  expect "no window" (corpusStarts 201 2 0 == [])
  expect "five windows over three starts" (corpusStarts 5 2 5 == [0, 0, 1, 1, 2])

open Text.GPT2BPE in
/-- The escapes of GPT-2's `vocab.json` reader: hexadecimal digits of both cases, a surrogate pair,
and a string with both. -/
def checkVocabularyEscapes : IO Unit := do
  expect "hexVal? reads both cases"
    (['0', '9', 'a', 'F', 'g'].map parseJsonStringAt.parseHex4?.hexVal? ==
      [some 0, some 9, some 10, some 15, none])
  expect "combineSurrogate joins U+D83D and U+DE00 into U+1F600"
    (parseJsonStringAt.combineSurrogate 0xD83D 0xDE00 == 0x1F600)
  expect "a vocabulary string with escapes"
    (parseJsonStringAt "\"\\u00e9\\ud83d\\ude00\"".toList.toArray 0 matches .ok ("é😀", 20))

/-- Run the text-data checks. -/
def run : IO Unit := do
  let fixtureDirectory : System.FilePath := ".lake/build/tmp"
  IO.FS.createDirAll fixtureDirectory
  checkDecimal
  checkCSV fixtureDirectory
  checkPPM fixtureDirectory
  checkCorpusWindows
  checkVocabularyEscapes
  IO.println "  text data: passed"

end TorchLeanTest.Data.Text
