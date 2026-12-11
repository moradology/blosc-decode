import Lean
import BloscProofs

open Lean

/- Discover the theorems by their defining module. This also audits private
    helpers and Lean-generated theorems such as equation lemmas. -/
run_cmd
  let modules := #[`BloscProofs.Shuffle, `BloscProofs.Zlib,
    `BloscProofs.ZstdFse, `BloscProofs.ZstdHufAndSeq, `BloscProofs.Neon, `BloscProofs.Wasm128]
  let env ← getEnv
  let indices ← modules.mapM fun m => do
    let some idx := env.getModuleIdx? m | throwError "Missing proof module {m}"
    pure idx
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut theorems := #[]
  for (name, decl) in env.constants.toList do
    let some idx := env.getModuleIdxFor? name | continue
    unless indices.contains idx do continue
    match decl with
    | .axiomInfo _ => throwError "Custom axiom declaration {name}"
    | .thmInfo _ => theorems := theorems.push name
    | _ => pure ()
  let mut named := 0
  let mut seen := #[]
  for name in theorems.qsort Name.lt do
    let deps ← collectAxioms name
    for ax in deps do
      unless allowed.contains ax do throwError "{name} depends on forbidden axiom {ax}"
      unless seen.contains ax do seen := seen.push ax
    let userName := privateToUserName name
    if modules.contains userName.getPrefix then
      named := named + 1
      logInfo m!"{userName}: {deps}"
  logInfo m!"Checked {named} named theorems and {theorems.size - named} auxiliary theorems."
  logInfo m!"Axiom dependencies: {seen.qsort Name.lt}"
