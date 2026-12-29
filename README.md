[![Workflow Status](https://github.com/zshift/evaluroll/workflows/main/badge.svg)](https://github.com/zshift/evaluroll/actions?query=workflow%3A%22main%22)
[![Crates.io](https://img.shields.io/crates/v/evaluroll.svg)](https://crates.io/crates/evaluroll)
[![docs.rs](https://img.shields.io/docsrs/evaluroll)](https://docs.rs/evaluroll/latest/evaluroll/)
[![dependency status](https://deps.rs/repo/github/zshift/evaluroll/status.svg?dummy=option)](https://deps.rs/repo/github/zshift/evaluroll)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Rust: 1.74+](https://img.shields.io/badge/rust-1.74+-93450a)](https://blog.rust-lang.org/2023/11/16/Rust-1.74.0.html)

# evaluroll

Evaluroll is a dice roll evaluator for tabletop games.
It supports dice notation and basic arithmetic,
as specified in the [roll20 spec](https://wiki.roll20.net/Dice_Reference#Roll20_Dice_Specification).
It also supports exploding, keeping and dropping dice, as well as parenthesized expressions.

It also supports parsing into an AST, which can be used to evaluate the expression multiple times.

## Examples

Parsing an expression into an AST:

```rust
let ast = evaluroll::parse("1d20")?;
```

Evaluating an AST:

```rust
use rand::rngs::SmallRng;
use evaluroll::Eval;

let ast = evaluroll::parse("1d20")?;

let mut rng: SmallRng = rand::make_rng();
let output = ast.eval(&mut rng)?;

assert_eq!(1, output.rolls.len());
assert!((1..=20).contains(&output.total));
```

Evaluating an expression directly:

```rust
let mut rng: SmallRng = rand::make_rng();
let output = evaluroll::eval(&mut rng, "1d20")?;

assert_eq!(1, output.rolls.len());
assert!((1..=20).contains(&output.total));
```

## Exploding dice

In `2d6!`, every 6 adds another d6, including a 6 on an extra roll.
If the rolls are 6, 6, 2 and 3, the total is 17. Each roll appears separately
in `Output::rolls`, so `2d6!kh2` keeps the two sixes for a total of 12.

You can change the trigger with a [Roll20 compare point](https://help.roll20.net/hc/en-us/articles/360037773133-Dice-Reference).
Use `d6!3` or `d6!=3` to explode on 3, `d6!>4` on 4 or higher, and `d6!<2`
on 2 or lower. Triggers that match every face and chains that require more
than 100,000 extra rolls in one dice pool return `Error::InvalidExpression`.

## Features

Evaluroll has the following features:

- `trace`: Enables tracing of the AST and the output of the parser.

License: MIT
