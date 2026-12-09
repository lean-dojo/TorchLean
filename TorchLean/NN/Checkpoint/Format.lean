/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Init.System.IO
public import TorchLean.NN.Data.Parsing
public import TorchLean.Tensor.Bytes
import TorchLean.NN.Data.Monad

/-!
# Binary Checkpoint IO

Internal framing helpers shared by TorchLean's binary checkpoint formats. Integer fields are
little-endian. A replacement write goes to a fresh sibling file, closes its handle, syncs the file
to disk and renames it over the destination, then syncs the directory. On filesystems with atomic
same-directory replacement a reader never sees a partially written checkpoint. A write that returns
has asked the system to sync the file and its directory (`syncPath`), so it survives a power loss
where the platform and the file system sync them.

Every binary format starts with a stable family magic followed by an unsigned 64-bit version.
Because the two fields are separate, a reader can tell a foreign file from a known checkpoint
written in an unsupported format version.
-/

@[expose] public section

namespace TorchLean
namespace Checkpoint

/-- Stable identity and current version of one binary checkpoint family. -/
structure Format where
  /-- Name used in diagnostics. -/
  name : String
  /-- Stable byte prefix shared by every version of this format. -/
  magic : ByteArray
  /-- Version written immediately after `magic`. -/
  version : Nat

/-- Write one natural number after checking that it fits in an unsigned 64-bit field. -/
def writeNat64 (formatName : String) (handle : IO.FS.Handle) (n : Nat) : IO Unit := do
  if n ≥ (2 : Nat) ^ 64 then
    throw <| IO.userError s!"{formatName}: metadata value does not fit in 64 bits: {n}"
  handle.write (Bytes.pushWordLE .empty 8 n)

/-- Read exactly `count` bytes with `Data.readExact` or report a truncated checkpoint. -/
def readExact (formatName : String) (handle : IO.FS.Handle) (count : Nat) : IO ByteArray := do
  match ← Data.readExact handle count id with
  | .ok bytes => pure bytes
  | .error got =>
      throw <| IO.userError
        s!"{formatName}: truncated checkpoint (wanted {count} bytes, got {got})"

/-- When `readExact formatName handle count` returns, it returns exactly `count` bytes. -/
theorem readExact_size {formatName : String} {handle : IO.FS.Handle} {count : Nat}
    {bytes : ByteArray} (h : MonadAttach.CanReturn (readExact formatName handle count) bytes) :
    bytes.size = count := by
  obtain ⟨read, hRead, h⟩ := LawfulMonadAttach.canReturn_bind_imp' h
  cases read with
  | error => exact absurd h EIO.not_canReturn_throw
  | ok read =>
      cases LawfulMonadAttach.eq_of_canReturn_pure h
      exact Data.readExact_size hRead

/-- Read one unsigned 64-bit little-endian field. -/
def readNat64 (formatName : String) (handle : IO.FS.Handle) : IO Nat := do
  let bytes ← readExact formatName handle 8
  pure (Bytes.wordFromLE bytes 0 8)

/-- Write a checkpoint header: the family magic, then the version as an unsigned 64-bit field. -/
def writeFormat (format : Format) (handle : IO.FS.Handle) : IO Unit := do
  handle.write format.magic
  writeNat64 format.name handle format.version

/--
Read and validate a binary checkpoint header against `format`.

A wrong magic means a different file family. A matching magic with another version fails with a
version diagnostic, so the file is never misreported as malformed payload data.
-/
def readFormat (format : Format) (handle : IO.FS.Handle) : IO Unit := do
  let magic ← readExact format.name handle format.magic.size
  if magic != format.magic then
    throw <| IO.userError s!"{format.name}: unsupported checkpoint family"
  let version ← readNat64 format.name handle
  if version != format.version then
    throw <| IO.userError <|
      s!"{format.name}: unsupported format version {version}; expected {format.version}."

/--
Ask the system to sync the file or directory `path` to its storage device (`fsync`). Where it does,
the contents of a file, or the entries of a directory, survive a power loss once this returns. A
file system that cannot sync that kind of file (`EINVAL`, `ENOTSUP`) is not an error, and on
Windows nothing is synced, so there a return promises nothing. With `skipUnreadable`, a path that
this process may not open for reading (`EACCES`, `EPERM`), as a directory that others may only pass
through, is passed over too. Every other failure, to open `path` or to sync it, is an error.
-/
@[extern "torchlean_sync_path"]
opaque syncPath (path : @& System.FilePath) (skipUnreadable : Bool := false) : IO Unit

/--
The target of the symbolic link `path` (`readlink`), or `none` if `path` is not a symbolic link. A
target that is not UTF-8 is an error, since no `System.FilePath` names it. Windows builds read no
links and return `none`.
-/
@[extern "torchlean_read_link"]
opaque readLink? (path : @& System.FilePath) : IO (Option System.FilePath)

/--
Sync with `sync` (`syncPath` with `skipUnreadable` by default) each directory that a lookup of
`path` reads an entry of: the parent of every directory or file that `path` names, outermost
first, up to the root of an absolute path or the current directory of a relative one, and for each
of them that is a symbolic link, the parents of its target (`readLink?`) the same way, a relative
target taken from the real directory that holds the link. So `path` is reachable after a power loss
as far as `sync` makes it. A missing component, or a link that does not resolve (dangling or in a
loop), is an error.
-/
partial def syncParents (path : System.FilePath)
    (sync : System.FilePath → IO Unit := fun path => syncPath path (skipUnreadable := true)) :
    IO Unit := do
  -- A root is the entry of no directory.
  if path.isAbsolute && path.parent.isNone then
    return
  if let some parent := path.parent then
    syncParents parent sync
  let parent := path.parent.getD "."
  sync parent
  if let some target ← readLink? path then
    -- A link that does not resolve fails here, as in a lookup, so a loop of links ends.
    discard path.metadata
    if target.isAbsolute then
      syncParents target sync
    else
      -- The real directory has no link on its path, so no link before this one is followed again.
      syncParents ((← IO.FS.realPath parent) / target) sync

/--
Create the directory `path` and the missing ones above it (`IO.FS.createDirAll`: an existing
directory is left as it is, and one that another process creates first counts as created here),
then sync with `sync` (`syncPath` with `skipUnreadable` by default) each directory that a lookup of
`path` reads an entry of (`syncParents`): the parent of every directory that `path` names, and
through a symbolic link the parents of its target. So `path` is reachable after a power loss as far
as `sync` makes it, whoever created its directories: one that exists already may come from a writer
that stopped before syncing its parent, and its parent is synced again. By default a parent that
this process may not read, such as a directory that others may only pass through, cannot be synced
and is passed over; every other failure of a sync is an error.
-/
protected def createDirAll (path : System.FilePath)
    (sync : System.FilePath → IO Unit := fun path => syncPath path (skipUnreadable := true)) :
    IO Unit := do
  IO.FS.createDirAll path
  syncParents path sync

/--
Write a checkpoint through an exclusively reserved sibling, which is synced to disk (`syncPath`)
after its handle is closed and then renamed over `path`, and sync the directory after the rename.

The callback must not keep the handle past its call, because `withFile` closes it when its last
reference is dropped.

A failed reservation leaves the existing sibling untouched. After the reservation, a write, sync or
rename failure removes only this writer's temporary file. A failure to sync the directory comes
after the rename has taken effect. On filesystems with atomic same-directory replacement, the
destination is never exposed as a partially written checkpoint.
-/
def writeAtomically
    (path : System.FilePath) (write : IO.FS.Handle → IO Unit) : IO Unit := do
  let timestamp ← IO.monoNanosNow
  let temporary := System.FilePath.mk s!"{path}.tmp-{timestamp}"
  -- Reserve before entering cleanup: a colliding name belongs to another writer.
  let writeError? ← IO.FS.withFile temporary IO.FS.Mode.writeNew fun handle => do
    try
      write handle
      handle.flush
      pure none
    catch error =>
      pure (some error)
  try
    if let some error := writeError? then
      throw error
    syncPath temporary
    IO.FS.rename temporary path
  catch error =>
    try
      IO.FS.removeFile temporary
    catch _ =>
      pure ()
    throw error
  -- The rename is durable once the directory entry is.
  syncPath (path.parent.getD ".")

end Checkpoint
end TorchLean
