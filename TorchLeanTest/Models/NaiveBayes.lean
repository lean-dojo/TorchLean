/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.NaiveBayes
public import TorchLeanTest.Harness

/-!
# Multinomial naive Bayes

Tests of `TorchLean.NaiveBayes` on a two-document corpus whose log scores are logarithms of
fractions, of its four errors, and of a seeded corpus against scikit-learn's
`MultinomialNB(alpha=1)`. The seeded
corpus and its expected values come from `scripts/checks/classical_reference.py naive_bayes`, run
with NumPy 2.5.0 and scikit-learn 1.7.2 on `numpy.random.default_rng(8)`.

* Closed forms: on the documents `a a b` labelled `x` and `b` labelled `y` the smoothed prior of
  each label is `(1 + 1) / (2 + 2) = 1/2`, and the conditionals are `3/5, 2/5` under `x` and
  `1/3, 2/3` under `y`. The scores of `a`, `b`, `a a a`, `a b a` and the empty document are the
  logarithms of the products, `log (3/10)` and so on, within `1e-15`, a few ulps of values below
  `4`. `a` and `a b` are labelled `x` and `b` is labelled `y`; the empty document ties, and the tie
  goes to the label whose first document comes first, either way round.
* Errors: an empty training set, a model without labels, an unknown label and an unknown word give
  `emptyTrainingData`, `noLabels`, `unknownLabel` and `unknownFeature` from `fit`, `score`,
  `predict` and `negLogLikelihood`, and the empty string is an ordinary label.
* Token ids: the same two documents with the words as the `Nat` ids `0`, `1` and the labels as
  `10`, `20` have the scores of the string fit bit for bit, its predictions and its tie, and an
  unknown id or label is reported as such.
* scikit-learn: twelve training and six held-out documents over six words from three classes.
  Given TorchLean's smoothed prior as `class_prior`, `MultinomialNB(alpha=1)` computes TorchLean's
  scores: `predict_joint_log_proba` agrees with `score` within `1e-13`, tens of ulps of scores
  above `-21`, `predict` agrees, and `-Σ predict_log_proba` at the true classes agrees with
  `negLogLikelihood` within `1e-13`. scikit-learn's own default prior is the class frequency, so
  without `class_prior` it differs.
* Learning: the counts fitted on the training documents classify all of them and all held-out
  documents correctly, and their training negative log-likelihood `0.183` is below `0.5` and below
  half of `12 log 3 = 13.18`, the loss before any document is seen, when every class has
  probability `1/3`. The held-out loss `0.080` is below `0.5` too.
-/

@[expose] public section

namespace TorchLeanTest.Models.NaiveBayes

open TorchLean
open TorchLeanTest.Harness (expect expectOk)

/-- Throw unless `result` is the error `expected`. -/
def expectError {κ τ α : Type} [Repr κ] [Repr τ] [BEq κ] [BEq τ] (label : String)
    (expected : TorchLean.NaiveBayes.Error κ τ) :
    Except (TorchLean.NaiveBayes.Error κ τ) α → IO Unit
  | .ok _ => throw <| IO.userError s!"{label}: expected {repr expected}, got a value"
  | .error e =>
    unless e == expected do
      throw <| IO.userError s!"{label}: expected {repr expected}, got {repr e}"

/-- The documents `a a b` labelled `x` and `b` labelled `y`. -/
def tiny : Array (TorchLean.NaiveBayes.Example String String) :=
  #[{ features := #["a", "a", "b"], label := "x" }, { features := #["b"], label := "y" }]

/-- The scores on `tiny` are logarithms of products of the smoothed probabilities, the predictions
follow the larger, and a tie goes to the label whose first document comes first. -/
def checkClosedForms : IO Unit := do
  let m ← expectOk "fit" (TorchLean.NaiveBayes.fit tiny)
  expect "labels in the order of their first document" (m.labels == #["x", "y"])
  expect "vocabulary and example count" (m.vocab.size == 2 && m.totalExamples == 2)
  for (doc, label, expected) in
      [(#["a"], "x", Float.log (3 / 10)), (#["a"], "y", Float.log (1 / 6)),
        (#["b"], "x", Float.log (1 / 5)), (#["b"], "y", Float.log (1 / 3)),
        (#["a", "a", "a"], "x", Float.log (27 / 250)), (#["a", "b", "a"], "y", Float.log (1 / 27)),
        (#[], "x", Float.log (1 / 2)), (#[], "y", Float.log (1 / 2))] do
    let value ← expectOk s!"score {doc} {label}"
      (TorchLean.NaiveBayes.score (α := Float) m doc label)
    Harness.assertApprox s!"score of {doc} under {label}" value expected 1e-15
  for (doc, expected) in [(#["a"], "x"), (#["b"], "y"), (#["a", "b"], "x"), (#[], "x")] do
    let label ← expectOk s!"predict {doc}" (TorchLean.NaiveBayes.predict m doc Float)
    expect s!"predict {doc} gave {label}, expected {expected}" (label == expected)
  let reversed ← expectOk "fit reversed" (TorchLean.NaiveBayes.fit tiny.reverse)
  let label ← expectOk "predict on the reversed fit"
    (TorchLean.NaiveBayes.predict reversed #[] Float)
  expect s!"the tie on the reversed corpus went to {label}" (label == "y")

/-- Each error of `NaiveBayes.Error` from every function that reports it, and the empty string as
an ordinary label. -/
def checkErrors : IO Unit := do
  expectError "fit #[]" .emptyTrainingData
    (TorchLean.NaiveBayes.fit (#[] : Array (TorchLean.NaiveBayes.Example String String)))
  let unlabelled : TorchLean.NaiveBayes String String :=
    { labelCounts := {}, featureCounts := {}, featureTotals := {}, labels := #[], vocab := #[],
      totalExamples := 0 }
  expectError "score without labels" .noLabels
    (TorchLean.NaiveBayes.score (α := Float) unlabelled #[] "x")
  expectError "predict without labels" .noLabels (TorchLean.NaiveBayes.predict unlabelled #[] Float)
  expectError "negLogLikelihood without labels" .noLabels
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) unlabelled #[])
  let m ← expectOk "fit" (TorchLean.NaiveBayes.fit tiny)
  expectError "score of an unknown label" (.unknownLabel "z")
    (TorchLean.NaiveBayes.score (α := Float) m #["a"] "z")
  expectError "negLogLikelihood of an unknown label" (.unknownLabel "z")
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) m #[{ features := #["a"], label := "z" }])
  expectError "predict of an unknown word" (.unknownFeature "c")
    (TorchLean.NaiveBayes.predict m #["a", "c"] Float)
  expectError "score of an unknown word" (.unknownFeature "c")
    (TorchLean.NaiveBayes.score (α := Float) m #["c"] "x")
  expectError "negLogLikelihood of an unknown word" (.unknownFeature "c")
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) m #[{ features := #["c"], label := "x" }])
  let empty ← expectOk "negLogLikelihood of no documents"
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) m #[])
  expect "negLogLikelihood of no documents is not 0" (empty == 0)
  let blank ← expectOk "fit with the empty label"
    (TorchLean.NaiveBayes.fit #[{ features := #["a"], label := "" }])
  let label ← expectOk "predict with the empty label"
    (TorchLean.NaiveBayes.predict blank #["a"] Float)
  expect "the empty label is not predicted" (label == "")

/-- `tiny` with the words `a`, `b` as the token ids `0`, `1` and the labels `x`, `y` as `10`, `20`.
-/
def tinyIds : Array (TorchLean.NaiveBayes.Example Nat Nat) :=
  #[{ features := #[0, 0, 1], label := 10 }, { features := #[1], label := 20 }]

/-- Token ids and numeric labels count as words and string labels do: the fit on `tinyIds` has the
scores of the fit on `tiny` at the matching documents and labels, bit for bit, the matching
predictions and tie, and reports unknown ids and labels. -/
def checkIds : IO Unit := do
  let words ← expectOk "fit" (TorchLean.NaiveBayes.fit tiny)
  let ids ← expectOk "fit on ids" (TorchLean.NaiveBayes.fit tinyIds)
  expect "labels in the order of their first document" (ids.labels == #[10, 20])
  let word (i : Nat) : String := if i == 0 then "a" else "b"
  let name (l : Nat) : String := if l == 10 then "x" else "y"
  for doc in [#[], #[0], #[1], #[0, 0, 0], #[0, 1, 0], #[1, 1, 0]] do
    for label in [10, 20] do
      let expected ← expectOk s!"score {doc} {label}"
        (TorchLean.NaiveBayes.score (α := Float) words (doc.map word) (name label))
      let value ← expectOk s!"score of ids {doc} {label}"
        (TorchLean.NaiveBayes.score (α := Float) ids doc label)
      expect s!"score of ids {doc} under {label}: {value}, words {expected}"
        (value.toBits == expected.toBits)
    let expected ← expectOk s!"predict {doc}"
      (TorchLean.NaiveBayes.predict words (doc.map word) Float)
    let label ← expectOk s!"predict ids {doc}" (TorchLean.NaiveBayes.predict ids doc Float)
    expect s!"predict ids {doc} gave {label}, words {expected}" (name label == expected)
  let reversed ← expectOk "fit reversed ids" (TorchLean.NaiveBayes.fit tinyIds.reverse)
  let label ← expectOk "predict on the reversed ids"
    (TorchLean.NaiveBayes.predict reversed #[] Float)
  expect s!"the tie on the reversed ids went to {label}" (label == 20)
  expectError "score of an unknown id" (.unknownFeature 2)
    (TorchLean.NaiveBayes.score (α := Float) ids #[0, 2] 10)
  expectError "negLogLikelihood of an unknown label" (.unknownLabel 30)
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) ids #[{ features := #[0], label := 30 }])

/-! The seeded corpus and the values that `classical_reference.py naive_bayes` prints. -/

section Reference

/-- Twelve training documents of four to seven words, each drawn from its class's distribution,
which puts `0.4` on each of two words of the class and `0.05` on each of the other four. -/
def training : Array (TorchLean.NaiveBayes.Example String String) :=
  #[{ features := #["gene", "cell", "gene", "gene", "cell"], label := "science" },
    { features := #["vote", "vote", "vote", "vote", "vote"], label := "politics" },
    { features := #["ball", "vote", "goal", "ball"], label := "sport" },
    { features := #["law", "law", "cell", "vote", "vote", "vote"], label := "politics" },
    { features := #["law", "cell", "cell", "gene"], label := "science" },
    { features := #["law", "vote", "vote", "vote", "goal"], label := "politics" },
    { features := #["goal", "goal", "law", "ball", "gene"], label := "sport" },
    { features := #["gene", "ball", "ball", "goal", "goal", "ball"], label := "sport" },
    { features := #["ball", "goal", "goal", "goal", "goal"], label := "sport" },
    { features := #["gene", "goal", "gene", "cell"], label := "science" },
    { features := #["vote", "goal", "vote", "vote"], label := "politics" },
    { features := #["goal", "law", "vote", "vote", "law"], label := "politics" }]

/-- Six held-out documents drawn the same way. -/
def heldOut : Array (TorchLean.NaiveBayes.Example String String) :=
  #[{ features := #["law", "law", "vote", "vote", "vote", "vote"], label := "politics" },
    { features := #["vote", "gene", "law", "vote"], label := "politics" },
    { features := #["gene", "gene", "gene", "cell", "cell"], label := "science" },
    { features := #["cell", "gene", "cell", "cell"], label := "science" },
    { features := #["cell", "goal", "goal", "goal", "ball", "ball"], label := "sport" },
    { features := #["goal", "cell", "ball", "ball", "goal", "goal", "gene"], label := "sport" }]

/-- scikit-learn's class order, the columns of the scores. -/
def classOrder : List String := ["politics", "science", "sport"]

/-- `predict_joint_log_proba` of the training documents. -/
def trainingScores : Array (Array Float) :=
  #[#[-16.699932393179996, -6.622701350192472, -14.09325811277119],
    #[-3.9201600340188056, -16.04395073581452, -13.923359075975792],
    #[-10.432731844638633, -12.406364576088135, -6.976383083840376],
    #[-8.743907807600328, -15.810335884633016, -17.181455613997276],
    #[-11.474185719466794, -6.876935488576712, -12.339238971525981],
    #[-6.408532891783293, -14.65765637469463, -12.313921163541693],
    #[-13.521878562832049, -12.018599045079371, -8.912723781879537],
    #[-18.747625236545254, -15.656185204805757, -8.705084417101293],
    #[-12.541049309820322, -13.27136201357474, -6.099313065119501],
    #[-12.572798008134901, -6.722784808749454, -9.631188770423773],
    #[-4.766305156526201, -12.406364576088135, -9.748971806080155],
    #[-7.449986766611453, -13.964509194134685, -12.313921163541691]]

/-- `predict_joint_log_proba` of the held-out documents. -/
def heldOutScores : Array (Array Float) :=
  #[#[-6.603841644104058, -17.60209535386107, -16.488308433437332],
    #[-7.194053392474253, -10.460454427032822, -10.95294461040609],
    #[-16.699932393179996, -6.622701350192472, -14.09325811277119],
    #[-12.572798008134901, -5.778323199908603, -13.032386152085929],
    #[-16.668183694865416, -15.11718870407307, -9.580553154455192],
    #[-20.10217089935056, -16.115717534184196, -11.740037403808564]]

/-- `-Σ predict_log_proba` at the true classes of the training documents. -/
def trainingNegLogLikelihood : Float := 0.18321400110638297

/-- `-Σ predict_log_proba` at the true classes of the held-out documents. -/
def heldOutNegLogLikelihood : Float := 0.07963896791531777

/-- `12 log 3`, the loss of the training documents when every class has probability `1/3`. -/
def uninformed : Float := 13.183347464017316

end Reference

/-- The fit on the seeded corpus has scikit-learn's scores, predictions and losses, classifies
every training and held-out document correctly, and lowers the training loss below `0.5` and half
of the uninformed loss. -/
def checkScikitLearn : IO Unit := do
  let m ← expectOk "fit" (TorchLean.NaiveBayes.fit training)
  expect s!"labels {m.labels}" (m.labels == #["science", "politics", "sport"])
  for (name, docs, scores) in [("training", training, trainingScores),
      ("held-out", heldOut, heldOutScores)] do
    for (doc, i) in docs.toList.zipIdx do
      for (label, j) in classOrder.zipIdx do
        let value ← expectOk s!"score {name} {i}"
          (TorchLean.NaiveBayes.score (α := Float) m doc.features label)
        Harness.assertApprox s!"{name} document {i}: score under {label}" value
          (scores[i]!)[j]! 1e-13
      let predicted ← expectOk s!"predict {name} {i}"
        (TorchLean.NaiveBayes.predict m doc.features Float)
      expect s!"{name} document {i}: predicted {predicted}, labelled {doc.label}"
        (predicted == doc.label)
  let loss ← expectOk "training loss"
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) m training)
  Harness.assertApprox "training negLogLikelihood" loss trainingNegLogLikelihood 1e-13
  expect s!"training loss {loss} is not below 0.5 and half of {uninformed}"
    (loss < 0.5 && loss < uninformed / 2)
  let held ← expectOk "held-out loss"
    (TorchLean.NaiveBayes.negLogLikelihood (α := Float) m heldOut)
  Harness.assertApprox "held-out negLogLikelihood" held heldOutNegLogLikelihood 1e-13
  expect s!"held-out loss {held} is not below 0.5" (held < 0.5)

/-- Run every check. -/
def run : IO Unit := do
  checkClosedForms
  checkErrors
  checkIds
  checkScikitLearn
  IO.println "naive bayes: closed forms, errors, token ids, scikit-learn parity and learning: ok"

end TorchLeanTest.Models.NaiveBayes
