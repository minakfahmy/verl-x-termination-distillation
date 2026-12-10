# Qwen smoke subset for review

Superseded by the [revised smoke subset](smoke-subset-review-v2.md), which removes the GPL v2 source and records corrected prompt contracts.

Eight upstream training prompts and four upstream validation prompts. Every prompt quality, MBPP+ overlap, and source-file license decision is PENDING. The evidence below verifies the archived root license bytes only. Confirm the prompt contract and file/docstring coverage, including nested and vendored terms and notice retention, before signing off on these exact prompts.

Frozen MBPP+ manifest SHA-256: `d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f`. The screen was rerun against all 20 task IDs, entry points, descriptions and behavior signals. The notes call out related tasks for manual review.

## Train

### lss

- Task ID `csn-python-v2-a7e5be3fe2b79e363cf9cc1d16fff8178346610cad92d18ea563f9657d862e94`.
- Repository `bxlab/bx-python` at `09cb725284803df90a468d910f2274628d8647de`. [Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L1656-L1666)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/LICENSE)
- Archived evidence `bxlab/bx-python/LICENSE`, SHA-256 `e3be793f7dd8387835fe781a4b8ffc6dce34aeb88605d83cfa2bd950aa02e80d`.
- MBPP+ assessment. Sum of squared numeric elements. Mbpp/65 sums a recursively flattened list without squaring. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def lss(inlist):

Squares each value in the passed list, adds up these squares and
returns the result.

Usage:   lss(inlist)
```

### normalizeBoolean

- Task ID `csn-python-v2-522670753960b00af6794149205772c17534c13df8dd2aef60d7548c313a056b`.
- Repository `robotools/fontParts` at `d2ff106fe95f9d566161d936a645157626568712`. [Pinned source](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/Lib/fontParts/base/normalizers.py#L721-L733)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/LICENSE)
- Archived evidence `robotools/fontParts/LICENSE`, SHA-256 `e46eaaeb3c7b163f48e23bc3d2825391023194d78885aaecf8f0cb212943a851`.
- MBPP+ assessment. Convert 0, 1 or bool to bool. The pilot boolean tasks test properties of structured input rather than boolean conversion. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def normalizeBoolean(value):

Normalizes a boolean.

* **value** must be an ``int`` with value of 0 or 1, or a ``bool``.
* Returned value will be a boolean.
```

### point_translate

- Task ID `csn-python-v2-c43b3afc5cd9b99fbb80ec3b38885d87e3af1b4a2bd04a4006f15bfd71817f82`.
- Repository `orbingol/NURBS-Python` at `b1c6a8b51cf143ff58761438e93ba6baef470627`. [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L281-L303)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/LICENSE)
- Archived evidence `orbingol/NURBS-Python/LICENSE`, SHA-256 `a288d0c4896c91da9b49e2f5da66b54121d35d65a266d46406eaf64fc6809692`.
- MBPP+ assessment. Translate coordinates by a displacement vector. The pilot has no coordinate translation task. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def point_translate(point_in, vector_in):

Translates the input points using the input vector.

:param point_in: input point
:type point_in: list, tuple
:param vector_in: input vector
:type vector_in: list, tuple
:return: translated point
:rtype: list
```

### anagrams

- Task ID `csn-python-v2-cd4353f2cbd464b4eb69f9f21d9bf9d2539e53362300ce511fe92f510bb0457b`.
- Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/anagrams.py#L9-L32)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Archived evidence `jilljenn/tryalgo/LICENSE`, SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f`.
- MBPP+ assessment. Group words by character multiset. The pilot string tasks remove characters, match a pattern or count substrings. Group ordering is unspecified. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def anagrams(w):

group a list of words into anagrams

:param w: list of strings
:returns: list of lists

:complexity:
    :math:`O(n k \log k)` in average, for n words of length at most k.
    :math:`O(n^2 k \log k)` in worst case due to the usage of a dictionary.
```

### intervals_union

- Task ID `csn-python-v2-8f16a4fcc5623dabb3327a52af0d83c54ddce8d4c5467b9ce18638a951577dba`.
- Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/intervals_union.py#L8-L29)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Archived evidence `jilljenn/tryalgo/LICENSE`, SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f`.
- MBPP+ assessment. Merge half-open numeric intervals. Mbpp/63 computes pair differences and Mbpp/64 sorts tuples by their second item. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def intervals_union(S):

Union of intervals

:param S: list of pairs (low, high) defining intervals [low, high)
:returns: ordered list of disjoint intervals with the same union as S
:complexity: O(n log n)
```

### fast_exponentiation2

- Task ID `csn-python-v2-352a67a20b92e69fe9ef8156631d8d2ec25ae00660c9500a28e87bc4827c3690`.
- Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/fast_exponentiation.py#L7-L26)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Archived evidence `jilljenn/tryalgo/LICENSE`, SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f`.
- MBPP+ assessment. Compute a modular power. The pilot contains no modular exponentiation problem. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def fast_exponentiation2(a, b, q):

Compute (a pow b) % q

:param int a b: non negative
:param int q: positive
:complexity: O(log b)
```

### binom

- Task ID `csn-python-v2-beb68b021858dd7e358bfef9b31ffbda6718b91910451092ef70543d3df7e82d`.
- Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L43-L52)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Archived evidence `jilljenn/tryalgo/LICENSE`, SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f`.
- MBPP+ assessment. Compute a binomial coefficient. Mbpp/67 counts set partitions via Bell numbers, a different result. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def binom(n, k):

Binomial coefficients for :math:`n \choose k`

:param n,k: non-negative integers
:complexity: O(k)
```

### matrix_transpose

- Task ID `csn-python-v2-2cf564de2f8a381a4ec9f5c9bb84167c412d82cef6292b92b8e534df9733ac89`.
- Repository `orbingol/NURBS-Python` at `b1c6a8b51cf143ff58761438e93ba6baef470627`. [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L342-L360)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/LICENSE)
- Archived evidence `orbingol/NURBS-Python/LICENSE`, SHA-256 `a288d0c4896c91da9b49e2f5da66b54121d35d65a266d46406eaf64fc6809692`.
- MBPP+ assessment. Swap matrix axes. Mbpp/12 sorts rows by their sums rather than transposing. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def matrix_transpose(m):

Transposes the input matrix.

The input matrix :math:`m` is a 2-dimensional array.

:param m: input matrix with dimensions :math:`(n \times m)`
:type m: list, tuple
:return: transpose matrix with dimensions :math:`(m \times n)`
:rtype: list
```

## Validation

### str_time_to_day_seconds

- Task ID `csn-python-v2-62dfbadd585d539cc09ee7a14dea32b938caa7b2d5a3e830e03067c9483ea302`.
- Repository `CxAalto/gtfspy` at `bddba4b74faae6c1b91202f19184811e326547e5`. [Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L204-L212)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/LICENSE.txt)
- Archived evidence `CxAalto/gtfspy/LICENSE.txt`, SHA-256 `a3852fa27c0db61e5303eb11987177445b57fe61f0edd5d92823e354a0e2b99d`.
- MBPP+ assessment. Convert an HH:MM:SS string to seconds. The pilot has no time conversion. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def str_time_to_day_seconds(time):

Converts time strings to integer seconds
:param time: %H:%M:%S string
:return: integer seconds
```

### to_triplets

- Task ID `csn-python-v2-623814372b446bc14b8a51d6b56a13f37705881ed95ca58b3b47cfb64a2267ce`.
- Repository `ManiacalLabs/BiblioPixel` at `fd97e6c651a4bbcade64733847f4eec8f7704b7c`. [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/colors/make.py#L76-L94)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/LICENSE)
- Archived evidence `ManiacalLabs/BiblioPixel/LICENSE`, SHA-256 `71788309718f0868ff2c9448dca71541f9529b12235301389b5f499996fc95ad`.
- MBPP+ assessment. Group flat color elements into complete triples. Mbpp/65 flattens and sums nested lists instead. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def to_triplets(colors):

Coerce a list into a list of triplets.

If `colors` is a list of lists or strings, return it as is.  Otherwise,
divide it into tuplets of length three, silently discarding any extra
elements beyond a multiple of three.
```

### class_name

- Task ID `csn-python-v2-41fc9d98d025cbd068ea44afd2c05b488fffe8875605f9c355de2716250fdddc`.
- Repository `ManiacalLabs/BiblioPixel` at `fd97e6c651a4bbcade64733847f4eec8f7704b7c`. [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/class_name.py#L1-L9)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/LICENSE)
- Archived evidence `ManiacalLabs/BiblioPixel/LICENSE`, SHA-256 `71788309718f0868ff2c9448dca71541f9529b12235301389b5f499996fc95ad`.
- MBPP+ assessment. Return an object or class name as a string. The pilot has no introspection task. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def class_name(c):

:param c: either an object or a class
:return: the classname as a string
```

### histogram

- Task ID `csn-python-v2-7b649512bed4e0785f51045cc45f428762972f7804a5e35e837f0837429e418c`.
- Repository `hobson/aima` at `3572b2fb92039b4a1abe384be8545560fbd3d470`. [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L432-L443)
- Archived root license matched the pinned upstream file byte for byte. [Pinned license 1](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/LICENSE.txt)
- Archived evidence `hobson/aima/LICENSE.txt`, SHA-256 `ae16a09a91cde1f866296af7fc30eb83133d64fa1731a358b7e131bfa8f74868`.
- MBPP+ assessment. Return value frequencies with optional binning and sort modes. Mbpp/19 detects whether any duplicate exists and Mbpp/66 counts only positive elements. Frequency counting is related to duplicate detection, so confirm the distinction on review. Automated screen returned no flag. Human decision PENDING.

```text
Implement this Python function. Return only Python code.

def histogram(values, mode=0, bin_function=None):

Return a list of (value, count) pairs, summarizing the input values.
Sorted by increasing value, or if mode=1, by decreasing count.
If bin_function is given, map it over values first.
```
