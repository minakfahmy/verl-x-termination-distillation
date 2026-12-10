# Revised Qwen smoke subset for review (v4)

Eight training and four validation candidates. This revision supersedes v3 and restricts histogram binning to None or a truthy callable. The v3 modular-exponentiation domain is preserved. All prompt, overlap and source-license approvals are PENDING. The twelve prompts below are proposed review text, with no manifest export.

Frozen MBPP+ manifest SHA-256: d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f. Rechecked all 20 pilot IDs, normalized entry points, descriptions and behavior signals for the revised text. Across the 12 prompts, task IDs, names, source ASTs and descriptions cleared duplicate checks and the two partitions have disjoint repositories.

## Replacement and license findings

- Removed lss (ID csn-python-v2-a7e5be3fe2b79e363cf9cc1d16fff8178346610cad92d18ea563f9657d862e94) after confirming the GPL v2 declaration in the pinned file header. This conflicts with the MIT-only rule, even though the repository root carries MIT terms. [Pinned header](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L1-L6)
- Promoted eratosthene from the training reserves, preserving its own task ID and source commit. Apply the same GPL exclusion to any other candidate from the affected stats.py file before finalizing the full dataset.
- Checked the full pinned source files for license notices and inspected the complete commit trees for licensing and notice files along each selected path, including nested license directories. Only the audited MIT root license was found for each retained file, and no conflicting file-level header was found in the retained set. No unresolved conflict was observed in this scoped check. Human coverage and attribution decisions remain pending.

## Prompt byte record

Each task below lists the SHA-256 of the original packet prompt and the proposed prompt, computed over UTF-8 text with LF newlines and no added trailing newline. The opening instruction, function signature, source URL and task ID are preserved. The revised specifications are derived from the pinned implementations except where a different boundary contract is explicitly identified. The full original text is in the unchanged dataset review packet.

## Train

### eratosthene

- Task ID `csn-python-v2-67ff7a04eb73d1420440a23d409562d460ded0921eca4e57927d1e82060ab44b`. Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/primes.py#L9-L24)
- Source file SHA-256 `b77f0a0b3280928e174adcdd288a22f3c7df1e8b67d2a85c07791bbab7666b30`. Archived root `LICENSE` SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f` matched the pinned license. [License file](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Original prompt SHA-256 `c9b8a5333a5c8e4bd6ba954cca81b93b7ec63eca9165b850af66a6fa7356b72d`. Revised prompt SHA-256 `96a9bc658fe1c513485ab7a55a5ce8ab8bea9497fee0cd9b1624af160c3b3d3c`.
- Change reason. Replaces lss from the training reserves. Makes the bound and smallest valid input explicit.
- MBPP+ automated flags: none. Prime enumeration has no equivalent among the 20 pilot tasks.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def eratosthene(n):

Given an integer n > 2, return an ascending list of every prime strictly less than n. For n = 3 return [2]. Use the sieve of Eratosthenes.
```

### normalizeBoolean

- Task ID `csn-python-v2-522670753960b00af6794149205772c17534c13df8dd2aef60d7548c313a056b`. Repository `robotools/fontParts` at `d2ff106fe95f9d566161d936a645157626568712`. [Pinned source](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/Lib/fontParts/base/normalizers.py#L721-L733)
- Source file SHA-256 `3f028442da29f19e2a2fbe1376633c39f10c0b6079a2dc99b3d41c8e8962f9aa`. Archived root `LICENSE` SHA-256 `e46eaaeb3c7b163f48e23bc3d2825391023194d78885aaecf8f0cb212943a851` matched the pinned license. [License file](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/LICENSE)
- Original prompt SHA-256 `fc3f3c62fe84b31c5df566bb8d25bb2f8caabc67cfe0accb45235150ce77eff5`. Revised prompt SHA-256 `e6ab5f1ec5a51d7301964845e18a28bc29a7917a7e5d0ac761a969a556a72379`.
- Change reason. Specifies the source's integer type check and error behavior.
- MBPP+ automated flags: none. Boolean conversion differs from the pilot's property predicates.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def normalizeBoolean(value):

Accept a bool or an int with value 0 or 1. Return the corresponding bool. Raise ValueError for all other values, including 0.0 and 1.0.
```

### point_translate

- Task ID `csn-python-v2-c43b3afc5cd9b99fbb80ec3b38885d87e3af1b4a2bd04a4006f15bfd71817f82`. Repository `orbingol/NURBS-Python` at `b1c6a8b51cf143ff58761438e93ba6baef470627`. [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L281-L303)
- Source file SHA-256 `ce2da50b4c9484882c18493d37e728bead5e490c37b5fe2b5fb14c898c0508e4`. Archived root `LICENSE` SHA-256 `a288d0c4896c91da9b49e2f5da66b54121d35d65a266d46406eaf64fc6809692` matched the pinned license. [License file](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/LICENSE)
- Original prompt SHA-256 `fb76ae35646126e1e66e93682d397bbefd04fd247db60840a52df51f1d6ccb1d`. Revised prompt SHA-256 `39b5fd2d4578fdd847230ef26a8017f9d385d7374fc33cbbd7cd84ff76b38074`.
- Change reason. The source uses zip, so unequal input lengths truncate instead of raising.
- MBPP+ automated flags: none. Coordinate translation has no equivalent in the pilot.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def point_translate(point_in, vector_in):

Accept nonempty lists or tuples of numeric coordinates. Return a list of the sums of corresponding components, ending when the shorter input ends. Raise ValueError if either input is empty or None. Other input types are outside the contract.
```

### anagrams

- Task ID `csn-python-v2-cd4353f2cbd464b4eb69f9f21d9bf9d2539e53362300ce511fe92f510bb0457b`. Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/anagrams.py#L9-L32)
- Source file SHA-256 `292d0caede4fec254fa2787d7534b17bdfd68a6303ae5ba7ec58730e9fa67494`. Archived root `LICENSE` SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f` matched the pinned license. [License file](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Original prompt SHA-256 `478aa506e475ffd3f06a0f92925a837ff05a57977861adf9cca2fcf908320d40`. Revised prompt SHA-256 `a3c523bb0f5ac9f23a8ba5a1cd1a7a3f3d3028b5d9bc467ca2261eae92c4ba89`.
- Change reason. Matches source behavior for repeated words, singleton groups, and unspecified ordering.
- MBPP+ automated flags: Mbpp/62. Grouping words by character multiset differs from Mbpp/19 testing whether a numeric array contains repeated elements. The concept filter flagged Mbpp/62, which asks for the minimum of a numeric list. Character-multiset grouping has no minimum-selection operation.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def anagrams(w):

Group the distinct strings in w by their exact character multiset. Matching is case sensitive, and all characters count. Include only groups with at least two distinct strings. Return a list of lists, with no required ordering among groups or within a group. Return [] if none qualify.
```

### intervals_union

- Task ID `csn-python-v2-8f16a4fcc5623dabb3327a52af0d83c54ddce8d4c5467b9ce18638a951577dba`. Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/intervals_union.py#L8-L29)
- Source file SHA-256 `a07f15a24a8a1912279886df73604bf4c3b0bc7c6e3265485e0c07ee20ec24cc`. Archived root `LICENSE` SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f` matched the pinned license. [License file](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Original prompt SHA-256 `9dc005fb9b0e9b320100bd06ae1dbad9c5d5756e30e949ac35ee0429b2280f5d`. Revised prompt SHA-256 `2a10693918a4f3ca5cc7b3640c0df328a19b9fb583799e9a8f4ba0027506679f`.
- Change reason. The source processes starts before ends at equal endpoints. Restrict inputs to nonempty intervals to avoid empty-interval artifacts.
- MBPP+ automated flags: none. Interval union differs from Mbpp/63 pair differences and Mbpp/64 sorting tuples by index.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def intervals_union(S):

Given a list of numeric endpoint pairs (low, high) with low < high, return the union of the half-open intervals as a list of endpoint tuples in ascending order. Merge overlapping intervals and intervals whose endpoints touch. An empty input returns []. Use O(n log n) time.
```

### fast_exponentiation2

- Task ID `csn-python-v2-352a67a20b92e69fe9ef8156631d8d2ec25ae00660c9500a28e87bc4827c3690`. Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/fast_exponentiation.py#L7-L26)
- Source file SHA-256 `38b582b59d0d41cb8e4351487f84ab57357b6d5c79b74ef370e98a94f0fd0dee`. Archived root `LICENSE` SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f` matched the pinned license. [License file](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Original prompt SHA-256 `73f1566bdb7a43fb004cbfa7cfa89be390b68fbd5aefec13c1dc4a01c53d3257`. Revised prompt SHA-256 `f475d72c11b42f1b7df5e79fcd901117ab3725343b661d3e8a3c6dc4a07c832c` (v3; previous v2 hash `82e63d26c3f77302fb813529e390c676b7adb1f6a25a6b93a766b7dbaa2e2ec9`).
- Change reason. V3 restricts the modulus to q >= 2 so the specified boundary behavior aligns with the archived implementation; v2 specified q = 1 although the archived source differs for b = 0.
- MBPP+ automated flags: none. Modular exponentiation has no pilot equivalent.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def fast_exponentiation2(a, b, q):

Given nonnegative integers a and b and an integer modulus q >= 2, return (a ** b) modulo q in O(log(b + 1)) time. For b = 0, return 1.
```

### binom

- Task ID `csn-python-v2-beb68b021858dd7e358bfef9b31ffbda6718b91910451092ef70543d3df7e82d`. Repository `jilljenn/tryalgo` at `89a4dd9655e7b6b0a176f72b4c60d0196420dfe1`. [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L43-L52)
- Source file SHA-256 `850cffc6e7eed98a59b4a05ef11d0c11aedf67288df5cd79bb3ffa8847b59eef`. Archived root `LICENSE` SHA-256 `e8b02cb17f8d6416c790ac53ea7fa8983e07a9ee5ccf2add907ff7a71f83f94f` matched the pinned license. [License file](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE)
- Original prompt SHA-256 `709e941ca7cfdff43ced7174f77791a10d76dcdd2908174e4bcc5f5a24b1f9a5`. Revised prompt SHA-256 `31b45b9d6bc173d15ab0a0cd62a2ac31834164ac19ef067899c36feecaae0b5e`.
- Change reason. Confirms the coefficient's boundary behavior from source.
- MBPP+ automated flags: none. Mbpp/67 asks for Bell numbers, which count set partitions rather than k-element subsets.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def binom(n, k):

Given nonnegative integers n and k, return the integer binomial coefficient n choose k. Return 1 for k = 0 and 0 when k > n. Use at most O(k) steps.
```

### matrix_transpose

- Task ID `csn-python-v2-2cf564de2f8a381a4ec9f5c9bb84167c412d82cef6292b92b8e534df9733ac89`. Repository `orbingol/NURBS-Python` at `b1c6a8b51cf143ff58761438e93ba6baef470627`. [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L342-L360)
- Source file SHA-256 `ce2da50b4c9484882c18493d37e728bead5e490c37b5fe2b5fb14c898c0508e4`. Archived root `LICENSE` SHA-256 `a288d0c4896c91da9b49e2f5da66b54121d35d65a266d46406eaf64fc6809692` matched the pinned license. [License file](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/LICENSE)
- Original prompt SHA-256 `4ddb5abdc956731324261ae1f7a09f49afb24103988b0798ea559f5bf104d8b8`. Revised prompt SHA-256 `efad74bc53660a787404f768bcd57f8e658272779f99bfa861c7bb44d7143f75`.
- Change reason. The source indexes the first row and assumes rectangular input.
- MBPP+ automated flags: none. Mbpp/12 sorts rows by sum rather than exchanging axes.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def matrix_transpose(m):

Given a nonempty rectangular matrix represented by a list or tuple of row lists or tuples, return its transpose as a list of lists. A single row becomes a single column. If all rows are empty, return []. Ragged rows and an empty outer container are outside the contract.
```

## Validation

### str_time_to_day_seconds

- Task ID `csn-python-v2-62dfbadd585d539cc09ee7a14dea32b938caa7b2d5a3e830e03067c9483ea302`. Repository `CxAalto/gtfspy` at `bddba4b74faae6c1b91202f19184811e326547e5`. [Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L204-L212)
- Source file SHA-256 `715d2415b5ddcd6b7173967e59dac9488d3286e9b66ccde8d630bae8789d2a08`. Archived root `LICENSE.txt` SHA-256 `a3852fa27c0db61e5303eb11987177445b57fe61f0edd5d92823e354a0e2b99d` matched the pinned license. [License file](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/LICENSE.txt)
- Original prompt SHA-256 `962402dfae5b4fe07ea984bfa82ca4e9a1917592b42168ef24c6fa1d0f75f2f6`. Revised prompt SHA-256 `fd855bdf1f5ac7da62dd9a3e1ce1db13752f3846c5c8cce5127bdf584ab4a6ff`.
- Change reason. Confirms the source parses integer fields and uses elapsed hours without wrapping.
- MBPP+ automated flags: none. Elapsed-time conversion has no pilot equivalent.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def str_time_to_day_seconds(time):

Given a colon-separated string of three integer fields H:M:S, return 3600 * H + 60 * M + S. Assume H is nonnegative and minutes and seconds are 0 through 59. Hours may exceed 23 and do not wrap. Padded and unpadded fields are valid. Malformed strings are outside the contract.
```

### to_triplets

- Task ID `csn-python-v2-623814372b446bc14b8a51d6b56a13f37705881ed95ca58b3b47cfb64a2267ce`. Repository `ManiacalLabs/BiblioPixel` at `fd97e6c651a4bbcade64733847f4eec8f7704b7c`. [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/colors/make.py#L76-L94)
- Source file SHA-256 `3fccc2a17512bacb3d598bc88ad8d6baf0fe3bf2c2f04ace699456461b2c5d8d`. Archived root `LICENSE` SHA-256 `71788309718f0868ff2c9448dca71541f9529b12235301389b5f499996fc95ad` matched the pinned license. [License file](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/LICENSE)
- Original prompt SHA-256 `b711c77540a5c1675cdc7bda214f1b0c7ef5dea8c14d435b6e16214f6c79db39`. Revised prompt SHA-256 `7b03a7f412651f01b944a0a4aa3653d050832a7323e987eefcfbe42c7c768c16`.
- Change reason. The source probes the first element of the first item. The supported nested/string cases pass through by identity; the numeric branch produces tuples.
- MBPP+ automated flags: Mbpp/65. Color grouping preserves or groups input; Mbpp/65 recursively flattens and sums numeric elements.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def to_triplets(colors):

Accept an empty list, a flat list of numeric color components, a list of strings, or a list of lists whose first inner list is nonempty. Return [] for an empty input. If the first item is a nonempty string or list, return the original outer list unchanged; assume the first string is nonempty for string-list inputs. For a flat numeric list, return a list of consecutive three-element tuples and discard any final one or two items. Mixed shapes and an empty first nested list are outside the contract.
```

### class_name

- Task ID `csn-python-v2-41fc9d98d025cbd068ea44afd2c05b488fffe8875605f9c355de2716250fdddc`. Repository `ManiacalLabs/BiblioPixel` at `fd97e6c651a4bbcade64733847f4eec8f7704b7c`. [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/class_name.py#L1-L9)
- Source file SHA-256 `3330e78dcca32714e8825ce7c8b8a5c3a6598daa39453407727bd83cd4bef7dc`. Archived root `LICENSE` SHA-256 `71788309718f0868ff2c9448dca71541f9529b12235301389b5f499996fc95ad` matched the pinned license. [License file](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/LICENSE)
- Original prompt SHA-256 `03d4fb9ba6c3fa145335b859b77a20695ec0f7bcebcc3a2fdd5b3359fc9ac36f`. Revised prompt SHA-256 `2b63b2cf95644715fe119ca47c036a712433dd68803fe0563f0f2869ade2295d`.
- Change reason. Matches the archived module-qualified name using the simple class name.
- MBPP+ automated flags: none. Class introspection has no pilot equivalent.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def class_name(c):

For a class c, use c itself; for an instance, use its type. Return the class's module name, a dot, and its simple class name. Use __name__ rather than __qualname__ for the class name, and keep the module prefix for built-in classes.
```

### histogram

- Task ID `csn-python-v2-7b649512bed4e0785f51045cc45f428762972f7804a5e35e837f0837429e418c`. Repository `hobson/aima` at `3572b2fb92039b4a1abe384be8545560fbd3d470`. [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L432-L443)
- Source file SHA-256 `d554ed80f011c5ff98f435db7ec1a7cce1dac343e0ab2c32e80ff926cfcd529b`. Archived root `LICENSE.txt` SHA-256 `ae16a09a91cde1f866296af7fc30eb83133d64fa1731a358b7e131bfa8f74868` matched the pinned license. [License file](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/LICENSE.txt)
- Original prompt SHA-256 `c01d7ea50127baa02b9b1ae49c6b009a5e45765c9085cacdd81b676eede6bd4e`. Revised prompt SHA-256 `67c5780ec981eb383b23a37350d058c5a62ab767f9f800ad0f7b116ec9fa9710` (v4; v3 SHA-256 `790468027201bd42437df3a67160a120449734f53df197e1a2168a31d1aed707`).
- Change reason. Preserves tie direction, empty input and binning. The pinned source applies bin_function only if it tests true; a falsey callable is outside v4's domain.
- MBPP+ automated flags: none. Related to Mbpp/19 and Mbpp/66, but computes a full frequency table rather than a duplicate predicate or positive-item count. Confirm separation in human review.
- Human prompt quality, license coverage and MBPP+ decisions: PENDING.

```text
Implement this Python function. Return only Python code.

def histogram(values, mode=0, bin_function=None):

Given a finite iterable of values, accept bin_function only when it is None or a callable that evaluates to True in a Boolean context. If it is None, use the original values as keys; otherwise apply the callable to each value and use its result as the key. Count occurrences of each key. A callable that evaluates to False is outside the input contract. Assume keys are hashable and mutually orderable. Return a list of (key, count) tuples, or [] for empty input. With mode = 0 sort by ascending key; with mode = 1 sort by descending count and then descending key for tied counts.
```

## MBPP+ reviewer recommendations

- **anagrams — recommend retain, PENDING.** Mbpp/62 selects a numeric minimum, whereas this task groups distinct strings by case-sensitive character multisets and drops singleton groups. Mbpp/19 only asks whether a duplicate exists.
- **to_triplets — recommend retain, PENDING.** Mbpp/65 recursively flattens and sums a nested list. This task preserves qualifying nested or string inputs by identity, or groups a flat numeric list into tuples without aggregation.
- **histogram — recommend retain, PENDING.** This task returns a sorted frequency table for all keys and can bin values. Mbpp/19 returns a duplicate-existence predicate and Mbpp/66 counts positive values only. Confirm that the shared counting operation is acceptable for the pilot.

## Reviewer decisions still required

- Verify MIT license coverage for each exact source file and any nested or vendored notices, and retain attribution.
- Make and record the human prompt-quality decision for all 12 prompts, including the revised `fast_exponentiation2` text.
- Record final semantic non-overlap decisions against the frozen MBPP+ pilot, especially `anagrams`, `to_triplets`, and related frequency-counting tasks.
- Obtain the appropriate project and GPU sign-off before exporting smoke manifests or submitting jobs.

**All decisions remain PENDING; this is a review-only document.**
