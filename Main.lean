import FormalQuantization.Execution
import Lean.Data.Json

open FormalQuantization Lean

namespace VerificationInput

/-! Decode rational parameters and check network dimensions. -/

def parseRational (value : Json) : Except String ℚ := do
  let entries ← value.getArr?
  if entries.size != 2 then
    throw "A rational must contain numerator and denominator strings"

  let numeratorString ← entries[0]!.getStr?
  let denominatorString ← entries[1]!.getStr?
  let some numerator := numeratorString.toInt?
    | throw "Invalid rational numerator"
  let some denominator := denominatorString.toNat?
    | throw "Invalid rational denominator"
  if denominator == 0 then throw "A rational denominator must be positive"

  return mkRat numerator denominator

def parseVector (length : ℕ) (value : Json) : Except String (Vec length) := do
  let entries ← value.getArr?
  let values ← entries.mapM parseRational

  if h_size : values.size = length then
    return Execution.arrayFunction values h_size
  else
    throw "Unexpected vector dimension"

def parseLinear
    (inputDim outputDim : ℕ)
    (value : Json) :
    Except String (Linear inputDim outputDim) := do
  let rows ← (← value.getObjVal? "weight").getArr?
  let weights ← rows.mapM (parseVector inputDim)
  let bias ← parseVector outputDim (← value.getObjVal? "bias")

  if h_size : weights.size = outputDim then
    return { weight := Execution.arrayFunction weights h_size, bias }
  else
    throw "Unexpected weight matrix dimension"

structure NetworkPair (inputDim : ℕ) where
  outputDim : ℕ
  architecture : Architecture inputDim outputDim
  original : Parameters architecture
  quantized : Parameters architecture

def parseNetwork
    (inputDim : ℕ)
    (dimensions : List ℕ)
    (original quantized : List Json) :
    Except String (NetworkPair inputDim) := do
  match dimensions, original, quantized with
  | [], [], [] => return ⟨inputDim, .empty inputDim, .empty, .empty⟩

  | outputDim :: remaining,
    originalLayer :: originalRest,
    quantizedLayer :: quantizedRest =>
      let originalParameters ← parseLinear inputDim outputDim originalLayer
      let quantizedParameters ← parseLinear inputDim outputDim quantizedLayer
      let rest ← parseNetwork outputDim remaining originalRest quantizedRest

      if remaining.isEmpty then
        return {
          outputDim := rest.outputDim
          architecture := .linear inputDim outputDim rest.architecture
          original := .linear originalParameters rest.original
          quantized := .linear quantizedParameters rest.quantized
        }
      else
        return {
          outputDim := rest.outputDim
          architecture := .linear inputDim outputDim (.relu rest.architecture)
          original := .linear originalParameters (.relu rest.original)
          quantized := .linear quantizedParameters (.relu rest.quantized)
        }

  | _, _, _ => throw "Layer counts do not match the architecture"

/-! Run a verifier or certify an enclosure of the original symbolic bound. -/

def rationalJson (value : ℚ) : Json :=
  Json.mkObj [
    ("numerator", toJson (toString value.num)),
    ("denominator", toJson (toString value.den))
  ]

def calculateResult
    (request : Json)
    (verifier : String)
    (rounded : Option ℚ) : Except String Json := do
  let dimensions ←
    (← (← request.getObjVal? "dimensions").getArr?).mapM Json.getNat?
  let inputDim :: remaining := dimensions.toList
    | throw "Missing input dimension"
  if inputDim == 0 || remaining.isEmpty || remaining.any (· == 0) then
    throw "Expected positive network dimensions and at least one linear layer"

  let original ← (← request.getObjVal? "original").getArr?
  let quantized ← (← request.getObjVal? "quantized").getArr?
  let network ← parseNetwork inputDim remaining original.toList quantized.toList

  let domainJson ← request.getObjVal? "domain"
  let lower ← parseRational (← domainJson.getObjVal? "lower")
  let upper ← parseRational (← domainJson.getObjVal? "upper")
  if upper < lower then throw "Input domain endpoints are reversed"
  let domain : InputDomain inputDim := ⟨fun _ => lower, fun _ => upper⟩

  match verifier with
  | "magnitude" =>
      return rationalJson
        (Execution.magnitudeBound domain network.original network.quantized)

  | "interval" =>
      return rationalJson
        (Execution.intervalBound domain network.original network.quantized)

  | "symbolic" =>
      return rationalJson
        (Execution.fastSymbolicBound domain network.original network.quantized)

  | "certificate" =>
      let some rounded := rounded
        | throw "A certificate requires the rounded bound"
      let some interval := Execution.SymbolicCertificate.bound
        domain network.original network.quantized
        | throw "The interval enclosure could not certify a symbolic branch"

      return Json.mkObj [
        ("reference_lower", rationalJson interval.lower),
        ("reference_upper", rationalJson interval.upper),
        ("absolute_gap",
          rationalJson (Execution.SymbolicCertificate.gap rounded interval))
      ]

  | _ => throw s!"Unknown verifier: {verifier}"

end VerificationInput

def main (arguments : List String) : IO UInt32 := do
  try
    let (inputPath, verifier, rounded) ← match arguments with
      | [inputPath, verifier] => pure (inputPath, verifier, none)

      | [inputPath, "certificate", numerator, denominator] => do
          let rounded ← IO.ofExcept
            (VerificationInput.parseRational (toJson #[numerator, denominator]))
          pure (inputPath, "certificate", some rounded)

      | _ =>
          throw (IO.userError
            ("Usage: formal-quantization INPUT.json VERIFIER " ++
              "[NUMERATOR DENOMINATOR]"))

    let contents ← IO.FS.readFile inputPath
    let request ← IO.ofExcept (Json.parse contents)
    let result ← IO.ofExcept
      (VerificationInput.calculateResult request verifier rounded)

    IO.println result.compress
    return 0
  catch error =>
    (← IO.getStderr).putStrLn error.toString
    return 1
