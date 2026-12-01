## Unreleased

 * Replaced `slice-deque` (unmaintained, RUSTSEC-2021-0047) with a small aligned buffer.
 * The parser no longer reads into uninitialized memory.
 * Replaced `twoway` (deprecated) with `memchr`.
 * Replaced `paste` (unmaintained) with `pastey`.
 * Updated `num_enum` to 0.7, which no longer depends on the unmaintained `derivative`.
 * Requires Rust 1.87 or newer.
 * Moved to Rust edition 2024.

## 0.2.3

 * Performance improvements in parser and tree deserializer.

## 0.2.2

 * Fixed few related bugs when the current buffer splits the beginning of processing instruction, comment or cdata.

## 0.2.1

 * Fixed bug when using `TreeDeserializer` to get data from the root element as well as some of its children.

## 0.2.0

 * Well tested, some features still missing.
 * API not stable, but is not expected to change much.

## 0.1.0
￼
 * API not stable.
 * Many TODOs remaining.
