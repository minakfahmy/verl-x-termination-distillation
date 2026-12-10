# Final dataset decisions

Review packet SHA-256 `325331e978a00c1173e28fb28d2d9e7baa1633ceca63f1e3ce842703c58e1b70`

240 selected, 0 factual blockers, 0 human approvals.

Copy approval-pending.json to a separate approval record after review. Provide reviewer and approval_reference. For each accepted row, set decision to APPROVED and record verified file_license_evidence, prompt_quality_evidence, and semantic_overlap_evidence. Keep IDs, splits, prompt hashes and packet hash unchanged. Reviewers can reference documented batch decisions with exact scope and substantiated evidence; blank fields are deliberate.

The GPLv2 pl task is excluded. The proposed MIT prune_empty_node swap is included for review and remains PENDING. See the prior batch sign-off for unchanged rows.

## split_lines — REPLACE

Prior task `csn-python-v2-491cda15bb896d9348eb84bdb8f106202fbc21193bedb4817bddea91c436e0b9`. Selected task `csn-python-v2-e6d803b494a76f204434964981dee0de20eddd865b23b5d7142667eb18f4fc55`.
Prompt SHA-256 `92a65c7373c62045a4a3b09a544b0b32bfe873c1ff98977e4d6099b9551b889f`.

Vendored source path needs separate license evidence; Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive". Reserve pinned MIT text and source verified; catalog notice hash differs. [Pinned selected source](https://github.com/graphql-python/graphql-core-next/blob/073dce3f002f897d40f9348ffd8f107815160540/graphql/language/printer.py#L323-L329)

```text
Implement this Python function. Return only Python code.

def wrap(start: str, string: str, end: str='') -> str:

Wrap string inside other strings at start and end.

If the string is not None or empty, then wrap with start and end, otherwise return
an empty string.
```

## downsample — REPLACE

Prior task `csn-python-v2-e617ae688cb8d990b43e8ecdf6266dbef33f172d29dc3ec1758844bfc7f85c06`. Selected task `csn-python-v2-ea16522240687b3e8d1bf4707da5c4d33dfbf471b8cdaca69e2bbfdbd4337b62`.
Prompt SHA-256 `ab6483c4cc6cb13654d67b75bde40b1e78ec738305cb59d095edb5a2e714ef8b`.

Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive". Reserve pinned MIT text and source verified; catalog notice hash differs. [Pinned selected source](https://github.com/orb-framework/orb/blob/575be2689cb269e65a0a2678232ff940acc19e5a/orb/core/connection_types/sql/sqlite/sqliteconnection.py#L51-L63)

```text
Implement this Python function. Return only Python code.

def dict_factory(cursor, row):

Converts the cursor information from a SQLite query to a dictionary.

:param      cursor | <sqlite3.Cursor>
            row    | <sqlite3.Row>

:return     {<str> column: <variant> value, ..}

Clarification: Use a cursor exposing description, a sequence whose entries store the column name at index zero. Use the matching indexed values from row. Later duplicate column names replace earlier ones.
```

## is_autosomal — REVISE

Prior task `csn-python-v2-3b77fb1ac229827acfd40b24055231d20877c4d8ae0ec9d40a0bd41c28b46950`. Selected task `csn-python-v2-3b77fb1ac229827acfd40b24055231d20877c4d8ae0ec9d40a0bd41c28b46950`.
Prompt SHA-256 `93dca750aab77bac103cff38f4d03fed00a4b7de1718fcaf57e785b57e50cfb4`.

Resolve the input, output, and side-effect contract against the pinned implementation. [Pinned selected source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/heterogeneity/chromhacks.py#L11-L22)

```text
Implement this Python function. Return only Python code.

def is_autosomal(chrom):

Accept canonical chromosome strings only: 1 through 22, X, Y, and MT, with optional lowercase chr prefix. Return True for the numeric autosomes, and False for X, Y, and MT. Other strings are outside this task's scope.
```

## max_interval_intersec — ACCEPT

Prior task `csn-python-v2-7f15172c58a45e40399fac5f06aa59c5572170118913c8a8cc23b1f17de9b8e7`. Selected task `csn-python-v2-7f15172c58a45e40399fac5f06aa59c5572170118913c8a8cc23b1f17de9b8e7`.
Prompt SHA-256 `3329a3c2791ba0f83f6c4238dd4c504c9e7f282945d33215ba656bd152f16b38`.

Mbpp/62 finds a list minimum. This sweeps intervals and returns depth and coordinate. [Pinned selected source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/max_interval_intersec.py#L8-L23)

```text
Implement this Python function. Return only Python code.

def max_interval_intersec(S):

determine a value that is contained in a largest number of given intervals

:param S: list of half open intervals
:complexity: O(n log n), where n = len(S)

Clarification: Require nonempty intervals with left < right, but allow an empty collection. Return (maximum_count, smallest maximizing coordinate), or (0, None) for an empty collection.
```

## write_graph — REVISE

Prior task `csn-python-v2-f0696c06b16abe45dcaa97720567d8f43a7c79d88816dd3ea1ce4ed8013a50eb`. Selected task `csn-python-v2-f0696c06b16abe45dcaa97720567d8f43a7c79d88816dd3ea1ce4ed8013a50eb`.
Prompt SHA-256 `4a85bf574a07c0dc08abd918a6e17d80389102d78fce8dd557dafc9af5036669`.

Resolve the input, output, and side-effect contract against the pinned implementation. [Pinned selected source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L73-L133)

```text
Implement this Python function. Return only Python code.

def write_graph(dotfile, graph, directed=False, node_label=None, arc_label=None, comment='', node_mark=set(), arc_mark=set()):

Write a DOT graph to dotfile using standard Python file I/O and return None. Use a sequence of outgoing neighbor iterables with vertices numbered 0 through len(graph)-1. Directed edges use ->. Undirected edges use -- and omit entries with source greater than destination. Emit all vertices, label them by index or index followed by the supplied label in brackets, and fill marked vertices light grey. If arc_label is supplied, omit arcs with value None and emit other labels as supplied. Color an arc red if its reverse pair is in arc_mark, or if it is undirected and its forward pair is in arc_mark. Restrict arc_mark to a set of integer pairs. Use the optional comment as the graph label. Assume labels and comments contain no quotation marks or newlines.
```

## nested_shape — REPLACE

Prior task `csn-python-v2-c622dc94a8a2ae90a557d10bcdd7e63e167000debaf65a77819cf268f3e5ddbe`. Selected task `csn-python-v2-3006263b8888f2eeaacfb5e4e896117501b7914441bd3c4c485e75c6a2c7e86d`.
Prompt SHA-256 `e16a692234edb8d30ff1af0f141bfb3724575dab6f1b5cc4d1c6e23130f42f4f`.

Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive". Reserve pinned MIT text and source verified; catalog notice hash differs. [Pinned selected source](https://github.com/mikedh/trimesh/blob/25e059bf6d4caa74f62ffd58ce4f61a90ee4e518/trimesh/util.py#L731-L748)

```text
Implement this Python function. Return only Python code.

def distance_to_end(file_obj):

Use a seekable binary stream with tell() and seek(). Restore its original position and return the end position minus the original position.
```

## absolute_abundance — ACCEPT

Prior task `csn-python-v2-52bb47b5c3ff5980fdc79d886a834fa94da9e12dac2d11232f3e522512a47b07`. Selected task `csn-python-v2-52bb47b5c3ff5980fdc79d886a834fa94da9e12dac2d11232f3e522512a47b07`.
Prompt SHA-256 `cc8f9682b944da7d8afd3355af0825fcd0a681684410802c851861608d29afad`.

Mbpp/66 counts positive elements. This normalizes per-sample abundance and computes a remainder. [Pinned selected source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L45-L65)

```text
Implement this Python function. Return only Python code.

def absolute_abundance(coverage, total_bases):

absolute abundance = (number of bases mapped to genome / total number of bases in sample) * 100

Clarification: Use a nonempty genome mapping with one record per sample and bases at record index zero, positive total_bases and no input key named Unassembled. Return per-genome percentage lists and add an Unassembled list equal to each column's remainder from 100.
```

## execute — REVISE

Prior task `csn-python-v2-04f902cfbf377c2a8f2a02a5eaa2610b5915980caea8b2bbd5e34131eee14322`. Selected task `csn-python-v2-04f902cfbf377c2a8f2a02a5eaa2610b5915980caea8b2bbd5e34131eee14322`.
Prompt SHA-256 `7f3759b9863053981834b8a315e257025a9630ec5a0c6955a185763975bbd554`.

Resolve the input, output, and side-effect contract against the pinned implementation. [Pinned selected source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L176-L189)

```text
Implement this Python function. Return only Python code.

def execute(cur, *args):

Use a cursor with an execute method and a SQL statement as the first positional argument. With only a statement, forward it directly and return the result without printing. With parameters, require one tuple of positional values and as many ? placeholders as values, with no literal question marks. Print a debug rendering with the repr of each value substituted, preserving literal percent signs. Forward the original statement and tuple unchanged to the cursor and return its result.
```

## explode_azure_storage_url — REPLACE

Prior task `csn-python-v2-bd2e4d451cdec331fb70ef6ead1697a8cc8165aa0cf03571fa917815fb6adf9b`. Selected task `csn-python-v2-e8ee36b3af21557b343a7155d2abea7f826f64f0b9f6e05c654acc42d1919bf1`.
Prompt SHA-256 `5c6b6b18d34dbe75bec09de17148c0c18b6d5173238b3daac20a93e9f6e802d5`.

Check applicability of pinned additional notice: https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/THIRD_PARTY_NOTICES.txt. Reserve pinned MIT text and source verified; catalog notice hash differs. [Pinned selected source](https://github.com/mikedh/trimesh/blob/25e059bf6d4caa74f62ffd58ce4f61a90ee4e518/trimesh/util.py#L1696-L1718)

```text
Implement this Python function. Return only Python code.

def split_extension(file_name, special=['tar.bz2', 'tar.gz']):

Convert file_name to str. Return the first entry in special that matches its end as a literal case-sensitive suffix. Otherwise return everything after the last period, or the entire string if there is no period.
```

## get_volumes_from — REVISE

Prior task `csn-python-v2-32995f1874437f4562518e144c67af8bad26597138e6a2d4988936fdeb13e830`. Selected task `csn-python-v2-32995f1874437f4562518e144c67af8bad26597138e6a2d4988936fdeb13e830`.
Prompt SHA-256 `8bf845095eb1cbc8a60a7e50a45195592181a159a25dc6baf966793b2be212fa`.

Resolve the input, output, and side-effect contract against the pinned implementation. [Pinned selected source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/runner/utils.py#L112-L167)

```text
Implement this Python function. Return only Python code.

def get_volumes_from(container_map, config_name, config, policy, include_volumes):

Return a list of strings. container_map supplies name and use_attached_parent_name. policy supplies default_volume_paths keyed by map name, plus naming callables aname and cname. config supplies ordered uses with name and readonly, and attaches with name. Split each use name at the first dot into head and tail, using an empty tail if absent. Ordinary uses are named with cname(map_name, head, tail). Append ':ro' for read-only uses. If include_volumes is true, use aname for any use name appearing in the current default-volume dictionary: pass (map_name, tail, head) in parent-name mode and (map_name, full_name) otherwise. Then append names for attaches using aname(map_name, attached.name, config_name if parent-name mode else None). If include_volumes is false, emit ordinary uses only, skipping names whose tail is a default-volume key in parent-name mode or whose full name is a default-volume key otherwise. Preserve input order.
```

