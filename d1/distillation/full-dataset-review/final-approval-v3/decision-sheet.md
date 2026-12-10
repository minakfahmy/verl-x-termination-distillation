# Exact v3 decisions

Packet SHA-256 `915c4865db7e6c9ce36e9aa9fd0c810a0e8b9848e5402aa3f3dfe66f4fb01c3b`.

All decisions remain PENDING. Review the changed prompts and same-split reserve notices.

The local audit reproduced the exact packet and all 21 scope hashes. The packet contains 200 training and 40 validation prompts. It passed the duplicate, split, and frozen 20-task MBPP+ screens with five row-level similarity findings documented for human disposition in the approval evidence. The pinned source and notice records are available for each selected task.

| Held v2 scope | Resolution in v3 |
| --- | --- |
| train-1 | Clarified duplicate and singleton handling in `anagrams`. Kept `this_and_prev` and removed the validation near-duplicate. |
| train-3 | Specified record indexes, lookup inputs and output for `get_protein_group_content`. |
| train-4 | Defined the object protocol for `select_nodeids` and exact output format for `val_to_mrc`. |
| train-5 | Defined the translator protocol for `setTabURLs`. Replaced `buff_internal_eval` with `daysInYear`. |
| train-6 | Defined the data and mock interfaces for both lookups. Replaced `sign_tx` with `pad`. |
| train-7 | Replaced `samtoolsMpileup` and `vcfutilsConsensus` with `parse_mtl` and `time_column_index`. Made `getSelectedTab` independent of prior setup and specified the local `tee` contract. |
| train-8 | Defined the input structure for `get_instance_volumes` and the regression-tree protocol for `print_tree_recursive`. |
| validation-1 | Specified `histogram` ordering and the `sample` object protocol. Replaced `to_triplets` with `is_child_uri`. |
| validation-2 | Replaced `pairwise` with `split_namespace`. Defined the input contracts for `permission_check` and `get_shared_secret`. |

Review the [exact prompts](review-packet.json), [scope membership](batch-scopes.json), [source and overlap evidence](approval-evidence.json), and [pinned source spans and reserve notice checks](change-evidence.json). Enter your identity, actual approval reference, and the evidence-backed decisions for the 21 scopes in a copy of the [pending attestation](batch-attestation-pending.json). Keep any scope pending if its license coverage, contract, or semantic separation needs further review.

## anagrams → anagrams

Previous ID `csn-python-v2-cd4353f2cbd464b4eb69f9f21d9bf9d2539e53362300ce511fe92f510bb0457b`. Selected ID `csn-python-v2-cd4353f2cbd464b4eb69f9f21d9bf9d2539e53362300ce511fe92f510bb0457b`.
Prompt SHA-256 `582d3022b553db664f21ca2e5f16cb53b63d5c7fe87511c566888c857aa1c78c`.

Pinned source deduplicates and drops singleton groups. [Pinned selected source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/anagrams.py#L9-L32)

```python
Implement this Python function. Return only Python code.

def anagrams(w):

Group distinct strings by identical multisets of characters, with case significant. Remove duplicate words before grouping. Return only groups containing at least two distinct words, as a list of lists. Group and member ordering is unspecified.
```

## to_triplets → is_child_uri

Previous ID `csn-python-v2-623814372b446bc14b8a51d6b56a13f37705881ed95ca58b3b47cfb64a2267ce`. Selected ID `csn-python-v2-3ccf559997469a67c2774e4e3a07bbd957b84a10cdfac22c6133c7c8b8b1851b`.
Prompt SHA-256 `4c8b000e7cd1a29ec73c09927e3937939ccdab0354963b09ea846c27f0cccc1e`.

Replace the ambiguous validation grouping prompt, whose flat-list path overlaps training chunking tasks, with a local path ancestry predicate. [Pinned selected source](https://github.com/mar10/wsgidav/blob/cec0d84222fc24bea01be1cea91729001963f172/wsgidav/util.py#L646-L657)

```python
Implement this Python function. Return only Python code.

def is_child_uri(parentUri, childUri):

Accept two nonempty slash-delimited path strings in the same leading-slash convention. Strip trailing slashes from both. Return whether the trimmed child path starts with the trimmed parent path followed by a slash. An equal path does not count as a child, and a partial component match does not count.
```

## histogram → histogram

Previous ID `csn-python-v2-7b649512bed4e0785f51045cc45f428762972f7804a5e35e837f0837429e418c`. Selected ID `csn-python-v2-7b649512bed4e0785f51045cc45f428762972f7804a5e35e837f0837429e418c`.
Prompt SHA-256 `91c1efef2db1ad1226ce126da8b2d6ed756509b4bef0901da2c328a9bda4065d`.

Match pinned sort and callable truthiness behavior. [Pinned selected source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L432-L443)

```python
Implement this Python function. Return only Python code.

def histogram(values, mode=0, bin_function=None):

Accept an iterable and optionally a bin_function that is None or a callable that evaluates to True. Apply that callable before counting. Assume counted keys are hashable and mutually orderable. Return (key, count) tuples in a list. For mode 0 sort by increasing key; for mode 1 sort by decreasing count, breaking ties by decreasing key. Empty input returns an empty list.
```

## get_protein_group_content → get_protein_group_content

Previous ID `csn-python-v2-1078ae5c6d6653907b857aa29a3c9a367f879f2137a10df2d00c4904e3fe7dcc`. Selected ID `csn-python-v2-1078ae5c6d6653907b857aa29a3c9a367f879f2137a10df2d00c4904e3fe7dcc`.
Prompt SHA-256 `09f5870a1bb7a3c1ce8926f217b35dd4ffbb65478ea9d00b1e9d459df2cd366a`.

Correct the docstring's conflicting output schema using the eight actual source fields. [Pinned selected source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/actions/mslookup/proteingrouping.py#L180-L200)

```python
Implement this Python function. Return only Python code.

def get_protein_group_content(pgmap, master):

Accept pgmap as an ordered mapping of protein identifiers to nonempty mappings of peptide identifiers to nonempty lists of PSM records. Each record has numeric score at index 1, evidence level at 2, and coverage at 3. For each protein in mapping order, return a list row with 0, master, protein identifier, number of peptides, total number of PSMs, sum of PSM scores, first PSM coverage, and first PSM evidence level, in that order. Use the first record of the first peptide in mapping order.
```

## select_nodeids → select_nodeids

Previous ID `csn-python-v2-fc979dea6ed1df9ffb97fac15d466e0ad9be9b17be28087f75f2653755e3124b`. Selected ID `csn-python-v2-fc979dea6ed1df9ffb97fac15d466e0ad9be9b17be28087f75f2653755e3124b`.
Prompt SHA-256 `ad9b0b2ca4a07bd694bfd940a788c33e6d84dcf19ba475f7966c475408a3859f`.

Source uses only two object methods and three record attributes. [Pinned selected source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L12-L37)

```python
Implement this Python function. Return only Python code.

def select_nodeids(xmrs, iv=None, label=None, pred=None):

Accept an object with nodeids() returning IDs in order and ep(id) returning a record with iv, pred and label attributes. Return a list of IDs whose attributes equal all corresponding non-None filters. A None filter imposes no restriction. No external package is required.
```

## val_to_mrc → val_to_mrc

Previous ID `csn-python-v2-15899fb70a28224e2d447f06f3c33457d023fb2f303f63463aae6937517a0add`. Selected ID `csn-python-v2-15899fb70a28224e2d447f06f3c33457d023fb2f303f63463aae6937517a0add`.
Prompt SHA-256 `9ad52233be7da4ccedeceb0d6ea247884c42602afc96b888cdd5e0745099cfec`.

Specify the exact pinned MARC control-field rendering. [Pinned selected source](https://github.com/WebarchivCZ/WA-KAT/blob/16d064a3a775dc1d2713debda7847ded52dd2a06/src/wa_kat/convertors/mrc.py#L116-L133)

```python
Implement this Python function. Return only Python code.

def val_to_mrc(code, val):

Convert code to str, right-pad with spaces to at least three characters without truncating, then append the literal string '   L ' followed by val formatted as a string. Return the result.
```

## buff_internal_eval → daysInYear

Previous ID `csn-python-v2-4ef2b7c47562a97fe2d66b5fbd13ea72b33be0d74e5ab9b614d04f4eb47b8398`. Selected ID `csn-python-v2-3b08feca0fd7df78b0bbc697fd092509d5634059bbce26b64ad3bfdeadf10ea8`.
Prompt SHA-256 `f68c683f215cd6fe8f50fc226de28226cce820d79bfe8e1a31ced004972d737f`.

Replace external BUFF model scoring with a local calendar task, narrowed to avoid the pinned implementation's century limitation. [Pinned selected source](https://github.com/bitesofcode/projex/blob/d31743ec456a41428709968ab11a2cf6c6c76247/projex/dates.py#L149-L168)

```python
Implement this Python function. Return only Python code.

def daysInYear(date):

Accept a positive integer year or a date-like object with an integer year attribute. Restrict inputs to years that are not multiples of 100. Return 366 when the year is divisible by four and 365 otherwise.
```

## setTabURLs → setTabURLs

Previous ID `csn-python-v2-6211d4dd6107b4ed6db2da08044da25fad6e609e4f29cbdd303e48b22afd828f`. Selected ID `csn-python-v2-6211d4dd6107b4ed6db2da08044da25fad6e609e4f29cbdd303e48b22afd828f`.
Prompt SHA-256 `67dd6ea63d3f6699f9f77021434396d7d10aba104803b5ad9346579ccaf051ee`.

Use only the exact attributes and translator method in source. [Pinned selected source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/webnav.py#L147-L162)

```python
Implement this Python function. Return only Python code.

def setTabURLs(tabs, webTranslator):

Accept a finite tree represented by an iterable of tab objects with linkURL, storeID and children attributes. Traverse in preorder. For each falsey linkURL assign webTranslator.linkTo(tab.storeID); leave truthy values unchanged. Recurse into each tab's children. Mutate tab objects and return None. The translator is a caller-supplied object; no package or network access is needed.
```

## find_snapshot_schedule_id → find_snapshot_schedule_id

Previous ID `csn-python-v2-d709675531068bec4473716ebd98cc9440b549b77896b498ba0cc8a5c522aa2e`. Selected ID `csn-python-v2-d709675531068bec4473716ebd98cc9440b549b77896b498ba0cc8a5c522aa2e`.
Prompt SHA-256 `4594457f3149d50a954bf248add0b5eae526046ba9d39432b926c4ae1933a0f6`.

Use the pinned dictionary schema without external service calls. [Pinned selected source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L409-L422)

```python
Implement this Python function. Return only Python code.

def find_snapshot_schedule_id(volume, snapshot_schedule_keyname):

Accept a dict with a schedules key holding ordered dictionaries. A schedule may lack type; when present, type is a dictionary that may lack keyname. Return id from the first schedule whose type.keyname equals snapshot_schedule_keyname. Matching schedules always have id. Raise ValueError when no match exists.
```

## get_location_id → get_location_id

Previous ID `csn-python-v2-22eeb385572d49e10ed7a369ac702796d892419d34571d26b2255df4ce4e1b9c`. Selected ID `csn-python-v2-22eeb385572d49e10ed7a369ac702796d892419d34571d26b2255df4ce4e1b9c`.
Prompt SHA-256 `b0a6756033af370963d0be3d6decf065e02c26ac2e184c9bdac2d9c0bebd9ab6`.

Specify the exact mocked lookup interface and failure behavior. [Pinned selected source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L91-L104)

```python
Implement this Python function. Return only Python code.

def get_location_id(manager, location):

Accept a supplied manager test double whose client mapping has a 'Location_Datacenter' entry. That entry exposes getDatacenters(mask=...) and returns ordered dict records containing name and id. Call it once with mask='mask[longName,id,name]'. Return the id of the first record whose name equals location. Raise ValueError if there is no match. No network access or real service client is needed.
```

## sign_tx → pad

Previous ID `csn-python-v2-bc6c1b807e3f478d2b3defd571d366982b4788b807a9941506fbc692c7db2119`. Selected ID `csn-python-v2-bfe4df5094d723191994eb50e99813a5780f429ba479efad874d8abe37e1ca0b`.
Prompt SHA-256 `c3db8ac44ffe65d71f150800aa729b29ad1d93401d6b4a432995aaac633e35f9`.

Replace the transaction-signing dependency and conflicting return documentation with pinned, self-contained string padding. [Pinned selected source](https://github.com/bitesofcode/projex/blob/d31743ec456a41428709968ab11a2cf6c6c76247/projex/security.py#L228-L238)

```python
Implement this Python function. Return only Python code.

def pad(text, bits=32):

Accept a string and an integer block size bits between 1 and 255. Let n be the block size minus the remainder of the string length divided by the block size. Append n copies of the character with code point n and return the padded string. An already aligned string receives an entire block of padding.
```

## samtoolsMpileup → parse_mtl

Previous ID `csn-python-v2-108bfd894add7896c5c230a5fd9bf4c7ec200cf9c3e8ccac64031b15815407be`. Selected ID `csn-python-v2-035467d678e40c0eed6f449be10553b5044475dd069bfbe6ca69497b8b36fe1a`.
Prompt SHA-256 `bb55f86b173bef31a0e5b952eea803dc056e866948345a43c6bdeaffe3428021`.

Replace the external samtools wrapper with an inert text parser. [Pinned selected source](https://github.com/mikedh/trimesh/blob/25e059bf6d4caa74f62ffd58ce4f61a90ee4e518/trimesh/exchange/wavefront.py#L16-L59)

```python
Implement this Python function. Return only Python code.

def parse_mtl(mtl):

Accept str or UTF-8 bytes containing simple material records. Read whitespace-separated lines; ignore lines with fewer than two tokens and unrecognized first tokens. A newmtl line starts a dict with newmtl set to the second token and map_Kd and Kd initially None. Set map_Kd to its second token and Kd to a list of floats for all tokens after Kd. Assume these properties only occur after newmtl. Return material dicts in input order.
```

## tee → tee

Previous ID `csn-python-v2-766f7011ef80f9192c131960c81171f090993592481039e78e1a078d87ef23bf`. Selected ID `csn-python-v2-766f7011ef80f9192c131960c81171f090993592481039e78e1a078d87ef23bf`.
Prompt SHA-256 `cea4943839c3a9340dc05b79a20d3dc69519f6124f0e9cb3fb58ce04b3a8007c`.

Define the platform, text-mode requirement, side effects, and return contract for the pinned standard-library wrapper. [Pinned selected source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/process.py#L26-L66)

```python
Implement this Python function. Return only Python code.

def tee(*popenargs, **kwargs):

On a POSIX system, accept arguments for subprocess.Popen for a trusted local command in text mode. Callers do not supply stdout or stderr. Capture those streams separately, echo output to the matching terminal stream while the process runs, and flush after each echo. Drain both streams after exit and return a tuple of the accumulated stdout and stderr strings. A nonzero exit status by itself does not raise an exception. Use only the standard library.
```

## vcfutilsConsensus → time_column_index

Previous ID `csn-python-v2-619effc23907b02f5076ba15d7f305dfe3befb71ad1d1d8b0d5bdeff49466b8e`. Selected ID `csn-python-v2-51dcf5debefcd05cbaed3ba819968c87ade6e83d6bb4a1e6b3f9318d8b8c455f`.
Prompt SHA-256 `bdceab5933209e809c2dac0c5c52a0787467ad5822405a8d8f0842d1a41cc7db`.

Replace the external command pipeline with exact pinned arithmetic and explicit rounding. [Pinned selected source](https://github.com/AguaClara/aguaclara/blob/8dd4e734768b166a7fc2b60388a24df2f93783fc/aguaclara/research/procoda_parser.py#L89-L102)

```python
Implement this Python function. Return only Python code.

def time_column_index(time, time_column):

Accept a real number time and a list of at least two increasing, equally spaced real times. Compute the interval as the difference between the first two entries and return int(round((time - first_time) / interval + 0.5)) using Python rounding. Do not clamp to the list bounds.
```

## getSelectedTab → getSelectedTab

Previous ID `csn-python-v2-c840cc50270fb712745874f6256994ff6eac077022d6a544a67393be4cfc5402`. Selected ID `csn-python-v2-c840cc50270fb712745874f6256994ff6eac077022d6a544a67393be4cfc5402`.
Prompt SHA-256 `32826164c5b6436029e6c43d4521bf736e3872963e1575ce64a2bd6628ca3eb2`.

State the pinned traversal and prefix protocol without requiring prior setTabURLs calls. [Pinned selected source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/webnav.py#L164-L198)

```python
Implement this Python function. Return only Python code.

def getSelectedTab(tabs, forURL):

Accept a finite tree of tabs with children and pre-populated string linkURL attributes, and an object with a string path attribute that omits the leading slash. Seek an exact match to '/' plus path in depth-first preorder. If none, choose the first tab with a matching URL path prefix after adding a trailing slash to its linkURL if absent, considering longer raw linkURL strings first and breaking ties in preorder. Return None if unmatched. Do not change the tabs or call any setup function.
```

## print_tree_recursive → print_tree_recursive

Previous ID `csn-python-v2-6abab6a2b58fcb9d5ee65aef7a06d3b0811d7b8008a04057a9ffcb4709d2dd5f`. Selected ID `csn-python-v2-6abab6a2b58fcb9d5ee65aef7a06d3b0811d7b8008a04057a9ffcb4709d2dd5f`.
Prompt SHA-256 `7f9d15c2fe295770794bf05947d4333eb6f168b1ef7e61606fe20fe804937d29`.

Narrow to the pinned regression branch, eliminating the array argmax dependency. [Pinned selected source](https://github.com/djgagne/hagelslag/blob/6fb6c3df90bf4867e13a97d3460b14471d107df1/hagelslag/util/output_tree_ensembles.py#L72-L116)

```python
Implement this Python function. Return only Python code.

def print_tree_recursive(tree_obj, node_index, attribute_names=None):

Return text for a finite regression tree using a supplied object with node_count, feature, weighted_n_node_samples, n_node_samples, threshold, value, children_left, and children_right. Restrict max_n_classes to 1. Index arrays by node_index. When starting at node zero, prepend node_count and a newline. For feature >= 0 emit 'b INDEX FEATURE WEIGHT COUNT THRESHOLD' and a newline, formatting WEIGHT to four fixed decimals and THRESHOLD in scientific notation with five digits after the decimal. FEATURE is its index or attribute_names[feature]. For feature < 0 emit 'l INDEX VALUE WEIGHT COUNT' and a newline; VALUE is value[node_index][0][0] converted to str. Visit positive child indices recursively, left first. Return the full string without file I/O.
```

## get_instance_volumes → get_instance_volumes

Previous ID `csn-python-v2-ec70df785b8e4075781c53ebbb6c7cf3a9f456f090447de98193d95c37898bc9`. Selected ID `csn-python-v2-ec70df785b8e4075781c53ebbb6c7cf3a9f456f090447de98193d95c37898bc9`.
Prompt SHA-256 `f21adb258b443572494d9509685a63a57c216ee6fad10a1ab3ba906bdb6ee928`.

Supply the exact pinned mapping contract and fallback. [Pinned selected source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/policy/utils.py#L81-L99)

```python
Implement this Python function. Return only Python code.

def get_instance_volumes(instance_detail, check_names):

Accept a dictionary. If it contains Mounts, iterate its mount records in order. Use each Destination as key and Source as value, except that when check_names is true use a truthy Name in preference to Source. Later records with the same key win. If Mounts is absent, return the truthy Volumes mapping directly, or an empty dict if missing or falsey. No Docker access is needed.
```

## sample → sample

Previous ID `csn-python-v2-e0fcdfb95025d3782a8d36677122ff075e733619fc689db67e0b40a406bcab72`. Selected ID `csn-python-v2-e0fcdfb95025d3782a8d36677122ff075e733619fc689db67e0b40a406bcab72`.
Prompt SHA-256 `32e3baa99e1f5fcb1624b5075e47d0142832f567863fe8b25fcdbd1d60fd62fe`.

Specify source precedence and the object protocol. [Pinned selected source](https://github.com/peri-source/peri/blob/61beed5deaaf978ab31ed716e8470d86ba639867/peri/states.py#L20-L44)

```python
Implement this Python function. Return only Python code.

def sample(field, inds=None, slicer=None, flat=True):

Accept a field object supporting indexing and ravel(), and assume ravel returns an indexable object with ravel(). If inds is not None, index field.ravel() by inds; otherwise if slicer is not None, take field[slicer].ravel(); otherwise use field. If flat is true call ravel() on that result before returning it. Assume each accessed value supports the invoked operations. No third-party import is required.
```

## permission_check → permission_check

Previous ID `csn-python-v2-72809112020752904e777f6623e47c21fe53dbf888eb99581a007c8629db35e4`. Selected ID `csn-python-v2-72809112020752904e777f6623e47c21fe53dbf888eb99581a007c8629db35e4`.
Prompt SHA-256 `9bc9bdef63dd84c513bbd13905988fa64396acc1b0a8a05cc235125030c0b5ca`.

Specify the pure in-memory permission test, defaults and error case. [Pinned selected source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/commands/utils.py#L31-L66)

```python
Implement this Python function. Return only Python code.

def permission_check(data, command_permissions, command=None, permissions=None):

Accept data with data['sender']['id'] and a mapping from permission names to containers of user IDs. If permissions is truthy use it. Otherwise, if command is truthy and has a permissions attribute use that attribute; if it lacks the attribute return True. If neither input is truthy raise RuntimeError. Return whether the sender ID belongs to any listed permission present in the mapping. Use plain supplied data and no external service.
```

## pairwise → split_namespace

Previous ID `csn-python-v2-19a27ea1ef5b1f3ece215a39444563a546a52cda1fa911852309386b2ab8a559`. Selected ID `csn-python-v2-8ca58b8d08df924a62e2f2079cfef8c8e155119cca04b2c4f794d46a3cf8c2bb`.
Prompt SHA-256 `6354a58a87ba02195d2814aa07d70666eadd9a3db4a69cbfbc78957ee1505de6`.

Replace the validation adjacency generator with a distinct Clark-notation parser. Keep training this_and_prev, task csn-python-v2-7c0146946c032336107b52fd230477f78516e35302299d2745d54b6c884c7ca1. [Pinned selected source](https://github.com/mar10/wsgidav/blob/cec0d84222fc24bea01be1cea91729001963f172/wsgidav/util.py#L373-L384)

```python
Implement this Python function. Return only Python code.

def split_namespace(clarkName):

Accept a string. If it starts with an opening brace and contains a closing brace, return the text inside the first brace pair and the remaining text as a tuple. Otherwise return a tuple of the empty string and the original string.
```

## get_shared_secret → get_shared_secret

Previous ID `csn-python-v2-e7e00b0184703e6ab162ab71c4e0058d0ff89258f5f43028319a9aff55da8ad1`. Selected ID `csn-python-v2-e7e00b0184703e6ab162ab71c4e0058d0ff89258f5f43028319a9aff55da8ad1`.
Prompt SHA-256 `a9a95b7ac7a753fc56c76c3d78b7f861962de786addfb08a947ba66e4f804710`.

State the exact caller-supplied numeric protocol and output format from the pinned function. [Pinned selected source](https://github.com/xeroc/python-graphenelib/blob/8bb5396bc79998ee424cf3813af478304173f3a6/graphenebase/memo.py#L18-L37)

```python
Implement this Python function. Return only Python code.

def get_shared_secret(priv, pub):

Accept a private-key object whose repr is a hexadecimal scalar and a public-key object exposing point(). The point supports multiplication by an integer scalar; the result exposes an integer x() coordinate between zero and 2**256 - 1. Return that coordinate as a 64-character lower-case hexadecimal string with leading zeros. Use the supplied point operations; no cryptographic library import is required.
```

