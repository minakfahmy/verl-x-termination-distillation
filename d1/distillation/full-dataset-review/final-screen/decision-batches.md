# Full dataset decision batches

All human approvals are PENDING. Accept is a recommendation. HOLD means evidence needs review. See batch-index.json for scope, hashes and grouped unresolved commits.

## REJECT

### train · pl

`csn-python-v2-d499cbfc2815cdb45ccf91fd134c0f453840581f551112f584efd3d7a61fc3e4` · [Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/pstat.py#L543-L555)
License: PENDING_POSSIBLE_LICENSE_CONFLICT. Repository tree: read.
Issues: PENDING_POSSIBLE_LICENSE_CONFLICT / File license marker at line 4: # General Public License (GPL) v2, the text of which can be found at / Pinned source line 4: Pinned file header explicitly declares GPL v2 / Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def pl(listoflists):

Prints a list of lists, 1 list (row) at a time.

Usage:   pl(listoflists)
Returns: None
```

## REVISE

### train · write

`csn-python-v2-dce82995fd9b6007d97b03a38c85ca22205cf68e137c563c2ab5961da354441d` · [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/file.py#L118-L135)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def write(scope, filename, lines, mode=['a']):

Writes the given string into the given file.
The following modes are supported:

  - 'a': Append to the file if it already exists.
  - 'w': Replace the file if it already exists.

:type  filename: string
:param filename: A filename.
:type  lines: string
:param lines: The data that is written into the file.
:type  mode: string
:param mode: Any of the above listed modes.
```

### train · normalizeBoolean

`csn-python-v2-522670753960b00af6794149205772c17534c13df8dd2aef60d7548c313a056b` · [Pinned source](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/Lib/fontParts/base/normalizers.py#L721-L733)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def normalizeBoolean(value):

Normalizes a boolean.

* **value** must be an ``int`` with value of 0 or 1, or a ``bool``.
* Returned value will be a boolean.
```

### train · dfs_iterative

`csn-python-v2-6b82d4a40542d527c896b4c2037ccd0a77ada703eec131e90d30a3dbb45483b5` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L25-L41)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def dfs_iterative(graph, start, seen):

DFS, detect connected component, iterative implementation

:param graph: directed graph in listlist or listdict format
:param int node: to start graph exploration
:param boolean-table seen: will be set true for the connected component
      containing node.
:complexity: `O(|V|+|E|)`
```

### train · part_sum

`csn-python-v2-efc1db1248756b52b164aa8cf0ec15d4f56efa5e88c3acb642e393de426e72f2` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum_divide.py#L8-L21)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def part_sum(x, i=0):

All subsetsums from x[i:]

:param x: table of values
:param int i: index defining suffix of x to be considered
:iterates: over all values, in arbitrary order
:complexity: :math:`O(2^{len(x)-i})`
```

### train · this_and_prev

`csn-python-v2-7c0146946c032336107b52fd230477f78516e35302299d2745d54b6c884c7ca1` · [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/graph/graph.py#L89-L99)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def this_and_prev(iterable):

Walk an iterable, returning the current and previous items
as a two-tuple.
```

### train · dfs_grid

`csn-python-v2-ab2732534943d557647e0e428910d260a87c64c0e5f674b3ba809e830ca529c5` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L86-L106)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def dfs_grid(grid, i, j, mark='X', free='.'):

DFS on a grid, mark connected component, iterative version

:param grid: matrix, 4-neighborhood
:param i,j: cell in this matrix, start of DFS exploration
:param free: symbol for walkable cells
:param mark: symbol to overwrite visited vertices
:complexity: linear
```

### train · reduce_multiline

`csn-python-v2-647d74e6b289adc5fc380c4a2531d2ac12315510dca39277e211738ae5d5952d` · [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L166-L177)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def reduce_multiline(string):

reduces a multiline string to a single line of text.


args:
    string: the text to reduce
```

### train · binom

`csn-python-v2-beb68b021858dd7e358bfef9b31ffbda6718b91910451092ef70543d3df7e82d` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L43-L52)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def binom(n, k):

Binomial coefficients for :math:`n \choose k`

:param n,k: non-negative integers
:complexity: O(k)
```

### train · fast_exponentiation2

`csn-python-v2-352a67a20b92e69fe9ef8156631d8d2ec25ae00660c9500a28e87bc4827c3690` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/fast_exponentiation.py#L7-L26)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def fast_exponentiation2(a, b, q):

Compute (a pow b) % q

:param int a b: non negative
:param int q: positive
:complexity: O(log b)
```

### train · read

`csn-python-v2-23d8150f8d2f4f26e4e40385b2158304168bb4412c2b3ad771bccb9f8545715a` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/horn_sat.py#L24-L52)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def read(filename):

reads a Horn SAT formula from a text file

:file format:
    # comment
    A     # clause with unique positive literal
    :- A  # clause with unique negative literal
    A :- B, C, D # clause where A is positive and B,C,D negative
    # variables are strings without spaces
```

### train · relative_abundance

`csn-python-v2-dbbd7207e14e0467fca5debb9b621faf6b25b4c39ac77860c14c5b5a7628fffd` · [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L67-L92)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def relative_abundance(coverage):

cov = number of bases / length of genome
relative abundance = [(cov) / sum(cov for all genomes)] * 100
```

### train · extract

`csn-python-v2-8da883252bb41672c03c0bd1acb27270109911da510de0430e1caca56eca31f8` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/huffman.py#L29-L46)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def extract(code, tree, prefix=[]):

Extract Huffman code from a Huffman tree

:param tree: a node of the tree
:param prefix: a list with the 01 characters encoding the path from
                the root to the node `tree`
:complexity: O(n)
```

### train · downsample

`csn-python-v2-e617ae688cb8d990b43e8ecdf6266dbef33f172d29dc3ec1758844bfc7f85c06` · [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/util.py#L637-L652)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def downsample(values, target_length):

Downsamples 1d values to target_length, including start and end.

Algorithm just rounds index down.

Values can be any sequence, including a generator.
```

### train · parse_cigar

`csn-python-v2-fa7997acbb922fcecb658dcf83db390d5358650024dd98a6941b9f2ffba2f449` · [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_variation.py#L83-L91)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def parse_cigar(cigar):

parse cigar string into list of operations
  e.g.: 28M1I29M2I6M1I46M ->
    [['28', 'M'], ['1', 'I'], ['29', 'M'], ['2', 'I'], ['6', 'M'], ['1', 'I'], ['46', 'M']]
```

### train · is_autosomal

`csn-python-v2-3b77fb1ac229827acfd40b24055231d20877c4d8ae0ec9d40a0bd41c28b46950` · [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/heterogeneity/chromhacks.py#L11-L22)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def is_autosomal(chrom):

Keep chromosomes that are a digit 1-22, or chr prefixed digit chr1-chr22
    
```

### train · bits_clear_in_range

`csn-python-v2-8b76ed7a5f7fdab43c77df7c3a3a36fc7d09f80b456fa46be8c14cc6e9c85002` · [Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/intervals/operations/__init__.py#L31-L40)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def bits_clear_in_range(bits, range_start, range_end):

Yield start,end tuples for each span of clear bits in [range_start,range_end)
```

### train · double_check_attribute

`csn-python-v2-4a436a3864b676e0e7e0c4ccaf3137d81a18b5587b518bd610c3f9974b2940f0` · [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L199-L219)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def double_check_attribute(object, setter, backup_attribute, custom_error_text=None):

Check if a parameter to be used is None, if it is, then check the specified backup attribute and throw
an error if it is also None.

Args:
    object: The original object
    setter: Any input object
    backup_attribute (str): Attribute in <object> to be double checked
    custom_error_text (str): If a custom string for the error should be raised

Raises:
     ValueError: If both setter and backup_attribute are None
```

### train · complete_features

`csn-python-v2-61b7eedbcdc9702824289a713899ece7f3cc171e32f8e7f85a186908aa682d90` · [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/rnaseq/gtf.py#L89-L98)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def complete_features(db):

iterator returning features which are complete (have a 'gene_id' and a
'transcript_id')
```

### train · bezout

`csn-python-v2-a2035a908b07e89f0153ef95319090555739176ec3ca5821d031a779ec50d628` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L19-L29)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def bezout(a, b):

Bezout coefficients for a and b

:param a,b: non-negative integers
:complexity: O(log a + log b)
```

### train · max_interval_intersec

`csn-python-v2-7f15172c58a45e40399fac5f06aa59c5572170118913c8a8cc23b1f17de9b8e7` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/max_interval_intersec.py#L8-L23)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def max_interval_intersec(S):

determine a value that is contained in a largest number of given intervals

:param S: list of half open intervals
:complexity: O(n log n), where n = len(S)
```

### train · write_graph

`csn-python-v2-f0696c06b16abe45dcaa97720567d8f43a7c79d88816dd3ea1ce4ed8013a50eb` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L73-L133)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def write_graph(dotfile, graph, directed=False, node_label=None, arc_label=None, comment='', node_mark=set(), arc_mark=set()):

Writes a graph to a file in the DOT format

:param dotfile: the filename.
:param graph: directed graph in listlist or listdict format
:param directed: true if graph is directed, false if undirected
:param weight: in matrix format or same listdict graph or None
:param node_label: vertex label table or None
:param arc_label: arc label matrix or None
:param comment: comment string for the dot file or None
:param node_mark: set of nodes to be shown in gray
:param arc_marc: set of arcs to be shown in red
:complexity: `O(|V| + |E|)`
```

### train · sanitize_dict

`csn-python-v2-3bace007b0aad0439882130f49da98e277a5093b94ddb390bf7367c9d769dda8` · [Pinned source](https://github.com/PMEAL/OpenPNM/blob/0547b5724ffedc0a593aae48639d36fe10e0baed/openpnm/utils/misc.py#L267-L280)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def sanitize_dict(input_dict):

Given a nested dictionary, ensures that all nested dicts are normal
Python dicts.  This is necessary for pickling, or just converting
an 'auto-vivifying' dict to something that acts normal.
```

### train · strip_end

`csn-python-v2-a6bc69dd7aec078356a70ee7059084d26eb38d60219523146338cc1b402e8c8b` · [Pinned source](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/hwrt/datasets/mfrdb.py#L91-L95)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def strip_end(text, suffix):

Strip `suffix` from the end of `text` if `text` has that suffix.
```

### train · levenshtein

`csn-python-v2-74aff7187f43204fbc979cda119a7c377fe48bfd6251ab9c45eec971fcd11587` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/levenshtein.py#L8-L25)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def levenshtein(x, y):

Levenshtein edit distance

:param x:
:param y: strings
:returns: distance
:complexity: `O(|x|*|y|)`
```

### train · bitScoreToEValue

`csn-python-v2-3e673188abc5227e21bc8316ca62fc30d3a319f9ee11fc82c7a7aba6f44c9eed` · [Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/dark/blast/score.py#L24-L42)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def bitScoreToEValue(bitScore, dbSize, dbSequenceCount, queryLength, lengthAdjustment):

Convert a bit score to an e-value.

@param bitScore: The C{float} bit score to convert.
@param dbSize: The C{int} total size of the database (i.e., the sum of
    the lengths of all sequences in the BLAST database).
@param dbSequenceCount: The C{int} number of sequences in the database.
@param queryLength: The C{int} length of the query.
@param lengthAdjustment: The C{int} length adjustment (BLAST XML output
    calls this the Statistics_hsp-len).
@return: A C{float} e-value.
```

### train · reverse

`csn-python-v2-ab27c93029da91c4c9b94eed5f48b1892b1b82f0ca99c12ec5f48c8badf3be5a` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L131-L137)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def reverse(graph):

replace all arcs (u, v) by arcs (v, u) in a graph
```

### train · readline

`csn-python-v2-78e2e0db7f2da13e92bc0a7d963497e5c41f0aee4deb8ff09a85a9c6cd8e8366` · [Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/align/maf.py#L203-L210)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def readline(file, skip_blank=False):

Read a line from provided file, skipping any blank or comment lines
```

### train · absolute_abundance

`csn-python-v2-52bb47b5c3ff5980fdc79d886a834fa94da9e12dac2d11232f3e522512a47b07` · [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L45-L65)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def absolute_abundance(coverage, total_bases):

absolute abundance = (number of bases mapped to genome / total number of bases in sample) * 100
```

### train · calc_custom

`csn-python-v2-322fd69af4e3d9a99cf33d5d18e75110f52b0d8ebe4baf47680c457495b64548` · [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L13-L27)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def calc_custom(custom, genome, scaffold, sequence, scaffold_coverage, total_bases):

custom = {(reads mapped to scaffold)/(total reads for sample)}/(length of scaffold)
```

### validation · str_time_to_day_seconds

`csn-python-v2-62dfbadd585d539cc09ee7a14dea32b938caa7b2d5a3e830e03067c9483ea302` · [Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L204-L212)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def str_time_to_day_seconds(time):

Converts time strings to integer seconds
:param time: %H:%M:%S string
:return: integer seconds
```

### validation · inversion_psf_shape_tag_from_inversion_psf_shape

`csn-python-v2-daa31eb4a56d098c545362157ed6a3aa497502ab90d7ef677e4d40974f0c1a6a` · [Pinned source](https://github.com/Jammy2211/PyAutoLens/blob/91e50369c7a9c048c83d217625578b72423cd5a7/autolens/pipeline/tagging.py#L73-L88)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def inversion_psf_shape_tag_from_inversion_psf_shape(inversion_psf_shape):

Generate an inversion psf shape tag, to customize phase names based on size of the inversion PSF that the     original PSF is trimmed to for faster run times.

This changes the phase name 'phase_name' as follows:

inversion_psf_shape = 1 -> phase_name
inversion_psf_shape = 2 -> phase_name_inversion_psf_shape_2
inversion_psf_shape = 2 -> phase_name_inversion_psf_shape_2
```

### validation · parse_defines

`csn-python-v2-6257f9697e8a11657aa977d28cceb877646534e92692abd65038610c81e3463e` · [Pinned source](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/acts.py#L229-L244)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def parse_defines(args):

This parses a list of define argument in the form of -DNAME=VALUE or -DNAME (
which is treated as -DNAME=1).
```

### validation · list_move_to_front

`csn-python-v2-5857dbb4e5330d4bb44108cc24089fb45b0ed20f4eb2c6e783430ca51af83107` · [Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/swhlab/common.py#L125-L131)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def list_move_to_front(l, value='other'):

if the value is in the list, move it to the front and return it.
```

### validation · queen_constraint

`csn-python-v2-b7c113c2fb76166ec9c65b5693a052459903edff7e4cf7f19886681b6656e023` · [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/csp.py#L392-L395)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def queen_constraint(A, a, B, b):

Constraint is satisfied (true) if A, B are really the same variable,
or if they are not in the same row, down diagonal, or up diagonal.
```

### validation · forwardSlash

`csn-python-v2-c7d790d90fd6901beeb7cb582c7047578cf8f6eb97798e495922670322d8c186` · [Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L625-L629)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def forwardSlash(listOfFiles):

convert silly C:\names\like\this.txt to c:/names/like/this.txt
```

### validation · class_name

`csn-python-v2-41fc9d98d025cbd068ea44afd2c05b488fffe8875605f9c355de2716250fdddc` · [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/class_name.py#L1-L9)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def class_name(c):

:param c: either an object or a class
:return: the classname as a string
```

### validation · fill

`csn-python-v2-a510194ab6ad2507ace3269012755b3c464f6b1496bea4207977a2c2cb88f89d` · [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/layout/geometry/strip.py#L22-L30)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def fill(strip, item, start=0, stop=None, step=1):

Fill a portion of a strip from start to stop by step with a given item.
If stop is not given, it defaults to the length of the strip.
```

### validation · execute

`csn-python-v2-04f902cfbf377c2a8f2a02a5eaa2610b5915980caea8b2bbd5e34131eee14322` · [Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L176-L189)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def execute(cur, *args):

Utility function to print sqlite queries before executing.

Use instead of cur.execute().  First argument is cursor.

cur.execute(stmt)
becomes
util.execute(cur, stmt)
```

### validation · memoize

`csn-python-v2-4af78201885b09771c3eb5658b66d0a75c4b9b0bfa1de8d2982dcb2191f765df` · [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L606-L624)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check that inputs, operation and output are specified without project context

```text
Implement this Python function. Return only Python code.

def memoize(fn, slot=None):

Memoize fn: make it remember the computed value for any argument list.
If slot is specified, store result in that slot of first argument.
If slot is false, store results in a dictionary.
```

### train · load_config_vars

`csn-python-v2-96e8907e71048aa17cf77c12dbd3ef9c0d7e30089b14c3a442f978deb459079b` · [Pinned source](https://github.com/Shapeways/coyote_framework/blob/cb29899b984a21d56bf65d0b1d907073948fe16c/coyote_framework/config/abstract_config.py#L100-L116)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def load_config_vars(target_config, source_config):

Loads all attributes from source config into target config

@type target_config: TestRunConfigManager
@param target_config: Config to dump variables into
@type source_config: TestRunConfigManager
@param source_config: The other config
@return: True
```

### train · set_cors_config

`csn-python-v2-1db90ed9f9b876e6e71dd2576ea09fb6a0dc9d4eecaeabc2f37efdc0e2e3d092` · [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/ext.py#L294-L306)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def set_cors_config(app):

Flask-Cors (3.x.x) extension set the config as CORS_*,
 But we'll hold the config in CORS key.
 This function will convert them to CORS_* values
:param app:
:return:
```

### train · get_volumes_from

`csn-python-v2-32995f1874437f4562518e144c67af8bad26597138e6a2d4988936fdeb13e830` · [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/runner/utils.py#L112-L167)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def get_volumes_from(container_map, config_name, config, policy, include_volumes):

Generates volume paths for the host config ``volumes_from`` argument during container creation.

:param container_map: Container map.
:type container_map: dockermap.map.config.main.ContainerMap
:param config_name: Container configuration name.
:type config_name: unicode | str
:param config: Container configuration.
:type config: dockermap.map.config.container.ContainerConfiguration
:param policy: Base policy for generating names and determining volumes.
:type policy: dockermap.map.policy.base.BasePolicy
:param include_volumes: Whether to include attached and their re-used volumes. This should not be done if Docker
  supports named volumes, because these are included in ``volumes`` with their paths.
:type include_volumes: bool
:return: List of shared volume mount points.
:rtype: list[unicode | str]
```

### train · norm_shape

`csn-python-v2-a91bdf0466f1abf9333764eee6f617c072b9f2fa9ba877b48b1b97d4cd7e88c0` · [Pinned source](https://github.com/dshean/pygeotools/blob/5ac745717c0098d01eb293ff1fe32fd7358c76ab/pygeotools/lib/malib.py#L1954-L1979)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def norm_shape(shape):

Normalize numpy array shapes so they're always expressed as a tuple,
even for one-dimensional shapes.

Parameters
    shape - an int, or a tuple of ints

Returns
    a shape tuple
```

### train · fix_jp2_image

`csn-python-v2-9424cd53b1d9a854db7c387e71de7e34ffd8a403d0fbf12bc1c500f053ad20bb` · [Pinned source](https://github.com/sentinel-hub/sentinelhub-py/blob/08a83b7f1e289187159a643336995d8369860fea/sentinelhub/io_utils.py#L344-L365)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def fix_jp2_image(image, bit_depth):

Because Pillow library incorrectly reads JPEG 2000 images with 15-bit encoding this function corrects the
values in image.

:param image: image read by opencv library
:type image: numpy array
:param bit_depth: bit depth of jp2 image encoding
:type bit_depth: int
:return: corrected image
:rtype: numpy array
```

### train · get_gene_seqs

`csn-python-v2-7b4b8bce25165696c407eed4c4331a581171a15ad55082a92fc95e6cee4c2a26` · [Pinned source](https://github.com/OLC-Bioinformatics/sipprverse/blob/d4f10cdf8e1a39dac0953db61c21c97efc6006de/pointfinder/PointFinder.py#L10-L23)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def get_gene_seqs(database_path, gene):

This function takes the database path and a gene name as inputs and 
returns the gene sequence contained in the file given by the gene name
```

### validation · refetch_for_update

`csn-python-v2-22a29379af202427ba8cbe2608bc2b5be1c5b9950d65366e748ddccc0f09d3f3` · [Pinned source](https://github.com/cltrudeau/django-awl/blob/70d469ef9a161c1170b53aa017cf02d7c15eb90c/awl/utils.py#L46-L56)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check named external dependency, object or runtime assumption

```text
Implement this Python function. Return only Python code.

def refetch_for_update(obj):

Queries the database for the same object that is passed in, refetching
its contents and runs ``select_for_update()`` to lock the corresponding
row until the next commit.

:param obj:
    Object to refetch
:returns:
    Refreshed version of the object
```

## HOLD

### train · separate_ctrlpts_weights

`csn-python-v2-1ae39b3d4b95360ee046a1a1f4a788e9285663fad9f8125ede6145279df738ae` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L217-L235)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def separate_ctrlpts_weights(ctrlptsw):

Divides weighted control points by weights to generate unweighted control points and weights vector.

This function is dimension agnostic, i.e. control points can be in any dimension but the last element of the array
should indicate the weight.

:param ctrlptsw: weighted control points
:type ctrlptsw: list, tuple
:return: unweighted control points and weights vector
:rtype: list
```

### train · vector_cross

`csn-python-v2-9affbc36820c8aed6d308021dfde82f6184ab820dc503d6a28b04f7a1a67dff4` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L20-L59)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def vector_cross(vector1, vector2):

Computes the cross-product of the input vectors.

:param vector1: input vector 1
:type vector1: list, tuple
:param vector2: input vector 2
:type vector2: list, tuple
:return: result of the cross product
:rtype: tuple
```

### train · split_lines

`csn-python-v2-491cda15bb896d9348eb84bdb8f106202fbc21193bedb4817bddea91c436e0b9` · [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py#L62-L107)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded / Vendored source path needs separate license evidence

```text
Implement this Python function. Return only Python code.

def split_lines(tokenlist):

Take a single list of (Token, text) tuples and yield one such list for each
line. Just like str.split, this will yield at least one item.

:param tokenlist: List of (token, text) or (token, text, mouse_handler)
                  tuples.
```

### train · point_translate

`csn-python-v2-c43b3afc5cd9b99fbb80ec3b38885d87e3af1b4a2bd04a4006f15bfd71817f82` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L281-L303)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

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

### train · find_multiplicity

`csn-python-v2-ee952ffcf524d8e3047487728090ba11a543e5dced9ddd0d4bade321815bf8eb` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/helpers.py#L115-L137)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def find_multiplicity(knot, knot_vector, **kwargs):

Finds knot multiplicity over the knot vector.

Keyword Arguments:
    * ``tol``: tolerance (delta) value for equality checking

:param knot: knot or parameter, :math:`u`
:type knot: float
:param knot_vector: knot vector, :math:`U`
:type knot_vector: list, tuple
:return: knot multiplicity, :math:`s`
:rtype: int
```

### train · backward_substitution

`csn-python-v2-95f9f8f58459916c5bc7cb13263241475edb2a9e57bf6a31d8017e693f0ebc03` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L487-L506)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def backward_substitution(matrix_u, matrix_y):

Backward substitution method for the solution of linear systems.

Solves the equation :math:`Ux = y` using backward substitution method
where :math:`U` is a upper triangular matrix and :math:`y` is a column matrix.

:param matrix_u: U, upper triangular matrix
:type matrix_u: list, tuple
:param matrix_y: y, column matrix
:type matrix_y: list, tuple
:return: x, column matrix
:rtype: list
```

### train · doolittle

`csn-python-v2-3967a198a30e66b5b9a08d50040e42b1f8823cdc2362c47489c68e3c84d366f1` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/_linalg.py#L14-L42)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def doolittle(matrix_a):

Doolittle's Method for LU-factorization.

:param matrix_a: Input matrix (must be a square matrix)
:type matrix_a: list, tuple
:return: a tuple containing matrices (L,U)
:rtype: tuple
```

### train · vector_is_zero

`csn-python-v2-08004a614b1387d9e2e4ca704e509dea3354862e02f91200a28478019fce598f` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L261-L278)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def vector_is_zero(vector_in, tol=1e-07):

Checks if the input vector is a zero vector.

:param vector_in: input vector
:type vector_in: list, tuple
:param tol: tolerance value
:type tol: float
:return: True if the input vector is zero, False otherwise
:rtype: bool
```

### train · normalize

`csn-python-v2-2896db572525066b728f4137af3b250132de44571a3a5e3c9f812ff2f3d7df89` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/knotvector.py#L69-L95)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def normalize(knot_vector, decimals=18):

Normalizes the input knot vector to [0, 1] domain.

:param knot_vector: knot vector to be normalized
:type knot_vector: list, tuple
:param decimals: rounding number
:type decimals: int
:return: normalized knot vector
:rtype: list
```

### train · matrix_transpose

`csn-python-v2-2cf564de2f8a381a4ec9f5c9bb84167c412d82cef6292b92b8e534df9733ac89` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L342-L360)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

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

### train · matrix_multiply

`csn-python-v2-3bff11910634e62cf782dcfb7a64a6e77033ed5360f5df070edd5f6ab5596d8b` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L363-L380)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def matrix_multiply(m1, m2):

Matrix multiplication (iterative algorithm).

The running time of the iterative matrix multiplication algorithm is :math:`O(n^{3})`.

:param m1: 1st matrix with dimensions :math:`(n \times p)`
:type m1: list, tuple
:param m2: 2nd matrix with dimensions :math:`(p \times m)`
:type m2: list, tuple
:return: resultant matrix with dimensions :math:`(n \times m)`
:rtype: list
```

### train · vector_sum

`csn-python-v2-535d0762df19fcc96eee75b8d6e3df45dd40858a7abf64e3df015a27d615d4ff` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L106-L122)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def vector_sum(vector1, vector2, coeff=1.0):

Sums the vectors.

This function computes the result of the vector operation :math:`\overline{v}_{1} + c * \overline{v}_{2}`, where
:math:`\overline{v}_{1}` is ``vector1``, :math:`\overline{v}_{2}`  is ``vector2`` and :math:`c` is ``coeff``.

:param vector1: vector 1
:type vector1: list, tuple
:param vector2: vector 2
:type vector2: list, tuple
:param coeff: multiplier for vector 2
:type coeff: float
:return: updated vector
:rtype: list
```

### train · combine_ctrlpts_weights

`csn-python-v2-fa5b7a0cb1002a5f6eb54dc33b2d2fd7ae6a252a1b3557bb9a2ced1c6cb5b598` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L190-L214)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def combine_ctrlpts_weights(ctrlpts, weights=None):

Multiplies control points by the weights to generate weighted control points.

This function is dimension agnostic, i.e. control points can be in any dimension but weights should be 1D.

The ``weights`` function parameter can be set to None to let the function generate a weights vector composed of
1.0 values. This feature can be used to convert B-Spline basis to NURBS basis.

:param ctrlpts: unweighted control points
:type ctrlpts: list, tuple
:param weights: weights vector; if set to None, a weights vector of 1.0s will be automatically generated
:type weights: list, tuple or None
:return: weighted control points
:rtype: list
```

### train · nested_shape

`csn-python-v2-c622dc94a8a2ae90a557d10bcdd7e63e167000debaf65a77819cf268f3e5ddbe` · [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/wandb_torch.py#L20-L42)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def nested_shape(array_or_tuple):

Figures out the shape of tensors possibly embedded in tuples
i.e 
[0,0] returns (2)
([0,0], [0,0]) returns (2,2)
(([0,0], [0,0]),[0,0]) returns ((2,2),2)
```

### train · flip_ctrlpts2d

`csn-python-v2-fb668ba32af3847152bd9bd0fe8a25eeee08a2583204ecb512a95ab2863d369e` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L61-L83)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def flip_ctrlpts2d(ctrlpts2d, size_u=0, size_v=0):

Flips a list of surface 2-D control points from *[u][v]* to *[v][u]* order.

:param ctrlpts2d: 2-D control points
:type ctrlpts2d: list, tuple
:param size_u: size in U-direction (row length)
:type size_u: int
:param size_v: size in V-direction (column length)
:type size_v: int
:return: flipped 2-D control points
:rtype: list
```

### validation · groupsFromKey

`csn-python-v2-ff0b8b109c6c7134b9a19dd81d7d3e72bf1043dd916b1273782fe326fe2bd9e3` · [Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L562-L586)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def groupsFromKey(keyFile='./key.txt'):

given a groups file, return a dict of groups.
Example:
    ### GROUP: TR
    16602083
    16608059
    ### GROUP: TU
    16504000
    16507011
```

### validation · get_sinks

`csn-python-v2-54f2e09154ead1a0d64a80a7777229e4a6161716dbcc8e81af3746021a7898f8` · [Pinned source](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/build.py#L344-L355)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_sinks(G):

A sink is a node with no children.
This means that this is the end of the line,
and it should be run last in topo sort. This
returns a list of all sinks in a graph
```

### train · get_protein_group_content

`csn-python-v2-1078ae5c6d6653907b857aa29a3c9a367f879f2137a10df2d00c4904e3fe7dcc` · [Pinned source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/actions/mslookup/proteingrouping.py#L180-L200)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_protein_group_content(pgmap, master):

For each master protein, we generate the protein group proteins
complete with sequences, psm_ids and scores. Master proteins are included
in this group.

Returns a list of [protein, master, pep_hits, psm_hits, protein_score],
which is ready to enter the DB table.
```

### train · Chunks

`csn-python-v2-6047fb538ce586b77c56c82431c81859620e44524b3d935f5e9bf50679a575d5` · [Pinned source](https://github.com/rodluger/everest/blob/6779591f9f8b3556847e2fbf761bdfac7520eaea/everest/mathutils.py#L58-L78)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def Chunks(l, n, all=False):

Returns a generator of consecutive `n`-sized chunks of list `l`.
If `all` is `True`, returns **all** `n`-sized chunks in `l`
by iterating over the starting point.
```

### train · dump_uvarint_b_into

`csn-python-v2-7dad137d718f89181e22aa029423159e5fe8c1b99125c2ce5925486e8398e1da` · [Pinned source](https://github.com/ph4r05/monero-serialize/blob/cebb3ba2aaf2e9211b1dcc6db2bab02946d06e42/monero_serialize/core/int_serialize.py#L75-L90)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def dump_uvarint_b_into(n, buffer, offset=0):

Serializes n as variable size integer to the provided buffer.
Buffer has to ha
:param n:
:param buffer:
:param offset:
:return:
```

### train · find_ss_regions

`csn-python-v2-e355f88948cd35512bd4ccf156b24de8cd432ff9e7bc6157a88b5105e58b1568` · [Pinned source](https://github.com/woolfson-group/isambard/blob/ebc33b48a28ad217e18f93b910dfba46e6e71e07/isambard/external_programs/dssp.py#L286-L335)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def find_ss_regions(dssp_residues):

Separates parsed DSSP data into groups of secondary structure.

Notes
-----
Example: all residues in a single helix/loop/strand will be gathered
into a list, then the next secondary structure element will be
gathered into a separate list, and so on.

Parameters
----------
dssp_residues : [list]
    Each internal list contains:
        [0] int Residue number
        [1] str Secondary structure type
        [2] str Chain identifier
        [3] str Residue type
        [4] float Phi torsion angle
        [5] float Psi torsion angle

Returns
-------
fragments : [[list]]
    Lists grouped in continuous regions of secondary structure.
    Innermost list has the same format as above.
```

### train · clean_names

`csn-python-v2-8e4247f8cd7769f3daaefc8c6162837abf0cd0a521318b03a1344255941058f9` · [Pinned source](https://github.com/lowandrew/OLCTools/blob/88aa90ac85f84d0bbeb03e43c29b0a9d36e4ce2a/biotools/fasta.py#L4-L37)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def clean_names(in_fasta, out_fasta='NA', method='split', delimiter='NA', truncate_value=10):

Takes a fasta file, and cleans up headers that are overly long. Default behaviour is to modify input fasta in place,
splitting title on whitespace. Can also truncate to a certain number of characters.
:param in_fasta: Path to input fasta file. Must be uncompressed.
:param out_fasta: Path to output fasta file. If not specified, input is modified in place.
:param method: Option between split on delimiter of your choice and truncate to number of characters.
:param delimiter: Delimiter to split on. Defaults to splitting on whitespace, but can be changed to anything.
:param truncate_value: Number of characters to truncate to if using method='truncate'
:return:
```

### train · strlimit

`csn-python-v2-61044272a82e54dfa86b2a363929873f7c25d3acc79b429096a797dec1b890f6` · [Pinned source](https://github.com/wummel/dosage/blob/a0109c3a46219f280e6e5e77183674e40da0f304/dosagelib/util.py#L546-L561)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def strlimit(s, length=72):

If the length of the string exceeds the given limit, it will be cut
off and three dots will be appended.

@param s: the string to limit
@type s: string
@param length: maximum length
@type length: non-negative integer
@return: limited string, at most length+3 characters long
```

### train · guess_mime_type

`csn-python-v2-f054beccc74e8a78d17b9083437150cf7521bd236f8a4a79ad37a02457dfc5a9` · [Pinned source](https://github.com/yyuu/botornado/blob/fffb056f5ff2324d1d5c1304014cfb1d899f602e/boto/utils.py#L678-L703)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def guess_mime_type(content, deftype):

Description: Guess the mime type of a block of text
:param content: content we're finding the type of
:type str:

:param deftype: Default mime type
:type str:

:rtype: <type>:
:return: <description>
```

### train · mask_reduce

`csn-python-v2-56e71663e9259ddd6887e10c5281e151e5551947740eb805cf232e2f08bc0908` · [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_array.py#L379-L402)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def mask_reduce(mask):

Reduce a boolean mask, removing all false slices in any dimension.

Parameters
----------
mask : ndarray with bool dtype
    The mask which is to be reduced

Returns
-------
    A boolean mask with no all False slices.
```

### train · get_email_content

`csn-python-v2-84bac6af55734d8b6206a53088f7738c8dfede97f6d504e59bd1c2f2c6bd9ba0` · [Pinned source](https://github.com/sirfoga/pyhal/blob/4394d8a1f7e45bea28a255ec390f4962ee64d33a/hal/internet/email/utils.py#L6-L14)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_email_content(file_path):

Email content in file

:param file_path: Path to file with email text
:return: Email text (html formatted)
```

### train · permutation_from_disjoint_cycles

`csn-python-v2-17bb33ffe895e2a898200d1f61cef7862426b0de6ccccd0e22779ad083692350` · [Pinned source](https://github.com/mabuchilab/QNET/blob/cc20d26dad78691d34c67173e5cd67dcac94208a/src/qnet/utils/permutations.py#L100-L119)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def permutation_from_disjoint_cycles(cycles, offset=0):

Reconstruct a permutation image tuple from a list of disjoint cycles
:param cycles: sequence of disjoint cycles
:type cycles: list or tuple
:param offset: Offset to subtract from the resulting permutation image points
:type offset: int
:return: permutation image tuple
:rtype: tuple
```

### train · list_replace

`csn-python-v2-679a5e3cee7e8d7286f037e34e8e334e472417a83799db01b0802d70cde0c4fc` · [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/utils.py#L193-L203)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def list_replace(subject_list, replacement, string):

To replace a list of items by a single replacement
:param subject_list: list
:param replacement: string
:param string: string
:return: string
```

### train · permutation_from_block_permutations

`csn-python-v2-96780c6885afc448c188a124c0b92f831e661211733b80555ae5cbf4871ed62a` · [Pinned source](https://github.com/mabuchilab/QNET/blob/cc20d26dad78691d34c67173e5cd67dcac94208a/src/qnet/utils/permutations.py#L166-L184)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def permutation_from_block_permutations(permutations):

Reverse operation to :py:func:`permutation_to_block_permutations`
Compute the concatenation of permutations

    ``(1,2,0) [+] (0,2,1) --> (1,2,0,3,5,4)``

:param permutations: A list of permutation tuples
                             ``[t = (t_0,...,t_n1), u = (u_0,...,u_n2),..., z = (z_0,...,z_nm)]``
:type permutations: list of tuples
:return: permutation image tuple
                ``s = t [+] u [+] ... [+] z``
:rtype: tuple
```

### train · extract_name_max_chars

`csn-python-v2-0e369718bb1b4e54f1e3dc9041f3b4c53b7357f45dbc4f904ea7bda39d3b1e08` · [Pinned source](https://github.com/sirfoga/pyhal/blob/4394d8a1f7e45bea28a255ec390f4962ee64d33a/hal/files/models/system.py#L117-L130)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def extract_name_max_chars(name, max_chars=64, blank=' '):

Extracts max chars in name truncated to nearest word

:param name: path to edit
:param max_chars: max chars of new name
:param blank: char that represents the blank between words
:return: Name edited to contain at most max_chars
```

### train · datetime_to_iso

`csn-python-v2-a44f2522ead1bf508b2cb54272bf20179d62060dd892f91d6794a1a182273f6e` · [Pinned source](https://github.com/sentinel-hub/sentinelhub-py/blob/08a83b7f1e289187159a643336995d8369860fea/sentinelhub/time_utils.py#L71-L86)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def datetime_to_iso(date, only_date=True):

Convert datetime format to ISO 8601 time format

This function converts a date in datetime instance, e.g. ``datetime.datetime(2017,9,14,0,0)`` to ISO format,
e.g. ``2017-09-14``

:param date: datetime instance to convert
:type date: datetime
:param only_date: whether to return date only or also time information. Default is ``True``
:type only_date: bool
:return: date in ISO 8601 format
:rtype: str
```

### train · buff_internal_eval

`csn-python-v2-4ef2b7c47562a97fe2d66b5fbd13ea72b33be0d74e5ab9b614d04f4eb47b8398` · [Pinned source](https://github.com/woolfson-group/isambard/blob/ebc33b48a28ad217e18f93b910dfba46e6e71e07/isambard/optimisation/optimizer.py#L47-L67)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def buff_internal_eval(params):

Builds and evaluates BUFF internal energy of a model in parallelization

Parameters
----------
params: list
    Tuple containing the specification to be built, the sequence
    and the parameters for model building.

Returns
-------
model.bude_score: float
    BUFF internal energy score to be assigned to particle fitness
    value.
```

### train · explode_azure_storage_url

`csn-python-v2-bd2e4d451cdec331fb70ef6ead1697a8cc8165aa0cf03571fa917815fb6adf9b` · [Pinned source](https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/blobxfer/util.py#L367-L385)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: Check applicability of pinned additional notice: https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/THIRD_PARTY_NOTICES.txt

```text
Implement this Python function. Return only Python code.

def explode_azure_storage_url(url):

Explode Azure Storage URL into parts
:param url str: storage url
:rtype: tuple
:return: (sa, mode, ep, rpath, sas)
```

### train · dependencies_order_of_build

`csn-python-v2-1f9f483bdc4ed9e0078cf0fe520823d8f8301c846f0425c2693cdf29588c2d99` · [Pinned source](https://github.com/raiden-network/raiden/blob/407ba15c72074e9de88771d6b9661ff4dc36bef5/raiden/network/rpc/client.py#L232-L262)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def dependencies_order_of_build(target_contract, dependencies_map):

Return an ordered list of contracts that is sufficient to successfully
deploy the target contract.

Note:
    This function assumes that the `dependencies_map` is an acyclic graph.
```

### train · tag_check_function

`csn-python-v2-08c167671eaa70aa072360413c3f5d25b929f6163721463fc63f8e15cc10cf56` · [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/client/docker_util.py#L37-L54)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def tag_check_function(tags):

Generates a function that checks whether the given image has any of the listed tags.

:param tags: Tags to check for.
:type tags: list[unicode | str] | set[unicode | str]
:return: Function that returns ``True`` if any of the given tags apply to the image, ``False`` otherwise.
:rtype: (unicode | str) -> bool
```

### train · averaging

`csn-python-v2-2906c4d3de2f6967e01ad7d8caffc83ad8842148ae664dabc0b86f0fbae18cfc` · [Pinned source](https://github.com/sibirrer/lenstronomy/blob/4edb100a4f3f4fdc4fac9b0032d2b0283d0aa1d6/lenstronomy/Util/util.py#L244-L256)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def averaging(grid, numGrid, numPix):

resize 2d pixel grid with numGrid to numPix and averages over the pixels
:param grid: higher resolution pixel grid
:param numGrid: number of pixels per axis in the high resolution input image
:param numPix: lower number of pixels per axis in the output image (numGrid/numPix is integer number)
:return:
```

### train · dump_with_fn

`csn-python-v2-b6192e4665dec56c8e938b6e352fb78a4d953d15e480035bcc068e08c5899c9f` · [Pinned source](https://github.com/ssato/python-anyconfig/blob/f2f4fb8d8e232aadea866c202e1dd7a5967e2877/src/anyconfig/backend/base.py#L577-L592)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def dump_with_fn(dump_fn, data, stream, **options):

Dump 'data' to a string if 'stream' is None, or dump 'data' to a file or
file-like object 'stream'.

:param dump_fn: Callable to dump data
:param data: Data to dump
:param stream:  File or file like object or None
:param options: optional keyword parameters

:return: String represents data if stream is None or None
```

### train · get_uniprot_evidence_level

`csn-python-v2-2761c43783b71a9212efc45c192222373bc6b3fe7ac527bc914db0e02262aad4` · [Pinned source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/readers/fasta.py#L119-L131)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_uniprot_evidence_level(header):

Returns uniprot protein existence evidence level for a fasta header.
Evidence levels are 1-5, but we return 5 - x since sorting still demands
that higher is better.
```

### train · invert_permutation

`csn-python-v2-707ec765896da1cbf58e07b93c1297dfa2b3f0ece3fd41d7890e25237498e348` · [Pinned source](https://github.com/mabuchilab/QNET/blob/cc20d26dad78691d34c67173e5cd67dcac94208a/src/qnet/utils/permutations.py#L32-L39)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def invert_permutation(permutation):

Compute the image tuple of the inverse permutation.

:param permutation: A valid (cf. :py:func:check_permutation) permutation.
:return: The inverse permutation tuple
:rtype: tuple
```

### train · setTabURLs

`csn-python-v2-6211d4dd6107b4ed6db2da08044da25fad6e609e4f29cbdd303e48b22afd828f` · [Pinned source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/webnav.py#L147-L162)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def setTabURLs(tabs, webTranslator):

Sets the C{linkURL} attribute on each L{Tab} instance
in C{tabs} that does not already have it set

@param tabs: sequence of L{Tab} instances
@param webTranslator: L{xmantissa.ixmantissa.IWebTranslator}
                      implementor

@return: None
```

### train · arg_type_to_string

`csn-python-v2-a7c54544449045749685c86d21980692c79da9d912ec09487c058feae7521978` · [Pinned source](https://github.com/sernst/cauldron/blob/4086aec9c038c402ea212c79fe8bd0d27104f9cf/cauldron/docgen/conversions.py#L1-L22)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def arg_type_to_string(arg_type) -> str:

Converts the argument type to a string

:param arg_type:
:return:
    String representation of the argument type. Multiple return types are
    turned into a comma delimited list of type names
```

### train · blum_blum_shub

`csn-python-v2-fa98dd3b3b63e379bbacbf4c48707b4f5cf397e5636cfad392387c5f7e1078d4` · [Pinned source](https://github.com/sirfoga/pyhal/blob/4394d8a1f7e45bea28a255ec390f4962ee64d33a/hal/maths/primes.py#L112-L135)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def blum_blum_shub(seed, amount, prime0, prime1):

Creates pseudo-number generator

:param seed: seeder
:param amount: amount of number to generate
:param prime0: one prime number
:param prime1: the second prime number
:return: pseudo-number generator
```

### train · remove_port

`csn-python-v2-f856fad01fbfa3febbb073c5f86bdb3b5a29573812db71c9ce8dd7087ed39863` · [Pinned source](https://github.com/twilio/twilio-python/blob/c867895f55dcc29f522e6e8b8868d0d18483132f/twilio/request_validator.py#L27-L37)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def remove_port(uri):

Remove the port number from a URI

:param uri: full URI that Twilio requested on your server

:returns: full URI without a port number
:rtype: str
```

### train · to_unicode

`csn-python-v2-452d192a24a6c65bcd26ebbd245d5445484db4b2ca3a79b13aa9c637b235d707` · [Pinned source](https://github.com/scanny/python-pptx/blob/d6ab8234f8b03953d2f831ff9394b1852db34130/pptx/compat/python3.py#L31-L39)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def to_unicode(text):

Return *text* as a unicode string. All text in Python 3 is unicode, so
this just returns *text* unchanged.
```

### train · intersperse

`csn-python-v2-af3a5d23a55d5bf1a82f127cdedac49fd1ba9d6030bccd2df7000d22ed4d33ea` · [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_list.py#L55-L72)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def intersperse(lis, value):

Put value between each existing item in list.

Parameters
----------
lis : list
    List to intersperse.
value : object
    Value to insert.

Returns
-------
list
    interspersed list
```

### train · find_snapshot_schedule_id

`csn-python-v2-d709675531068bec4473716ebd98cc9440b549b77896b498ba0cc8a5c522aa2e` · [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L409-L422)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def find_snapshot_schedule_id(volume, snapshot_schedule_keyname):

Find the snapshot schedule ID for the given volume and keyname

:param volume: The volume for which the snapshot ID is desired
:param snapshot_schedule_keyname: The keyname of the snapshot schedule
:return: Returns an int value indicating the volume's snapshot schedule ID
```

### train · latexify_u3col

`csn-python-v2-919179c00ca1cef10d6f368680cca3c541e424d509273dcf3cbffa43f913e8c2` · [Pinned source](https://github.com/pkgw/pwkit/blob/d40957a1c3d2ea34e7ceac2267ee9635135f2793/pwkit/latex.py#L195-L213)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def latexify_u3col(obj, **kwargs):

Convert an object to special LaTeX for uncertainty tables.

This conversion is meant for uncertain values in a table. The return value
should span three columns. The first column ends just before the decimal
point in the main number value, if it has one. It has no separation from
the second column. The second column goes from the decimal point until
just before the "plus-or-minus" indicator. The third column goes from the
"plus-or-minus" until the end. If the item being formatted does not fit this
schema, it can be wrapped in something like '\multicolumn{3}{c}{...}'.
```

### train · get_formatted_rule

`csn-python-v2-0222e626575be4b06c91ec3f59a423c20306816445f73e79f8e71e108be84f4e` · [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/CLI/firewall/edit.py#L108-L132)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_formatted_rule(rule=None):

Helper to format the rule into a user friendly format.

:param dict rule: A dict containing one rule of the firewall
:returns: a formatted string that get be pushed into the editor
```

### train · basis_function_ders_one

`csn-python-v2-08e9ef02abba9dae31053fd911875520d5a284edc9dcd32d1e7c71d0c04d6563` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/helpers.py#L384-L477)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def basis_function_ders_one(degree, knot_vector, span, knot, order):

Computes the derivative of one basis functions for a single parameter.

Implementation of Algorithm A2.5 from The NURBS Book by Piegl & Tiller.

:param degree: degree, :math:`p`
:type degree: int
:param knot_vector: knot_vector, :math:`U`
:type knot_vector: list, tuple
:param span: knot span, :math:`i`
:type span: int
:param knot: knot or parameter, :math:`u`
:type knot: float
:param order: order of the derivative
:type order: int
:return: basis function derivatives
:rtype: list
```

### train · get_module_plugins

`csn-python-v2-65323cc95becd4dcad6ff5c8b2ad52d4658572dd634f0bd222814b0d689105c5` · [Pinned source](https://github.com/wummel/dosage/blob/a0109c3a46219f280e6e5e77183674e40da0f304/dosagelib/loader.py#L73-L91)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_module_plugins(module, classobj):

Return all subclasses of a class in the module.
If the module defines __all__, only those entries will be searched,
otherwise all objects not starting with '_' will be searched.
```

### train · usernameFromRequest

`csn-python-v2-fb833fc3f45db7ec2825b00b3919367a99661ffdd80b94b1f924bd9801b08377` · [Pinned source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/websession.py#L34-L47)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def usernameFromRequest(request):

Take an HTTP request and return a username of the form <user>@<domain>.

@type request: L{inevow.IRequest}
@param request: A HTTP request

@return: A C{str}
```

### train · get_location_id

`csn-python-v2-22eeb385572d49e10ed7a369ac702796d892419d34571d26b2255df4ce4e1b9c` · [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L91-L104)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_location_id(manager, location):

Returns location id

:param manager: The storage manager which calls this function.
:param location: Datacenter short name
:return: Returns location id
```

### train · get_scaled_bounds

`csn-python-v2-c7af570d8d5f719e6b5f1881a9f677873e50021beb5cb9f64f4bbd2c465b19fa` · [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/artists/_helpers.py#L444-L492)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_scaled_bounds(ax, position, *, distance=0.1, factor=200):

Get scaled bounds.

Parameters
----------
ax : Axes object
    Axes object.
position : {'UL', 'LL', 'UR', 'LR'}
    Position.
distance : number (optional)
    Distance. Default is 0.1.
factor : number (optional)
    Factor. Default is 200.

Returns
-------
([h_scaled, v_scaled], [va, ha])
```

### train · sign_tx

`csn-python-v2-bc6c1b807e3f478d2b3defd571d366982b4788b807a9941506fbc692c7db2119` · [Pinned source](https://github.com/richardkiss/pycoin/blob/1e8d0d9fe20ce0347b97847bb529cd1bd84c7442/pycoin/coins/tx_utils.py#L113-L131)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def sign_tx(network, tx, wifs=[], **kwargs):

:param tx: a transaction
:param wifs: the list of WIFs required to sign this transaction.
:return: :class:`Tx <Tx>` object, modified in place

This is a convenience function used to sign a transaction.
The transaction must have "unspents" set by, for example, calling tx.unspents_from_db.

Returns the signed Tx transaction, or raises an exception.

Usage::

    >> sign_tx(network, tx, wifs=["KwDiBf89QgGbjEhKnhXJuH7LrciVrZi3qYjgd9M7rFU73sVHnoWn"])
```

### train · confirm

`csn-python-v2-b77a38b2d3811f9dad34c88df9227eeaf789dfebf04727cab0c9cbd8d94e6887` · [Pinned source](https://github.com/sernst/cauldron/blob/4086aec9c038c402ea212c79fe8bd0d27104f9cf/cauldron/cli/interaction/query.py#L7-L28)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def confirm(question: str, default: bool=True) -> bool:

Requests confirmation of the specified question and returns that result

:param question:
    The question to print to the console for the confirmation
:param default:
    The default value if the user hits enter without entering a value
```

### train · find_endurance_tier_iops_per_gb

`csn-python-v2-98e60865b5d195acd89075dbf24a559119d53d2fe0f1cc42ae796156c3d70307` · [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L171-L191)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def find_endurance_tier_iops_per_gb(volume):

Find the tier for the given endurance volume (IOPS per GB)

:param volume: The volume for which the tier level is desired
:return: Returns a float value indicating the IOPS per GB for the volume
```

### train · joint_shape

`csn-python-v2-d15502654c2e18f29973a72427b3fab295ce71ebfd33bf70d136577907f2e4d7` · [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_array.py#L160-L179)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def joint_shape(*args) -> tuple:

Given a set of arrays, return the joint shape.

Parameters
----------
args : array-likes

Returns
-------
tuple of int
    Joint shape.
```

### train · pop_option

`csn-python-v2-6683cbf4c7115f4ce9cf746efad559d2d39e795274bc9cd759b1174a4d897cae` · [Pinned source](https://github.com/pkgw/pwkit/blob/d40957a1c3d2ea34e7ceac2267ee9635135f2793/pwkit/cli/__init__.py#L350-L372)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def pop_option(ident, argv=None):

A lame routine for grabbing command-line arguments. Returns a boolean
indicating whether the option was present. If it was, it's removed from
the argument string. Because of the lame behavior, options can't be
combined, and non-boolean options aren't supported. Operates on sys.argv
by default.

Note that this will proceed merrily if argv[0] matches your option.
```

### train · chunk_list

`csn-python-v2-784d6c9c2918326c487852ba69e5dbedda4762fb641ef2053e1c31e60fb407b3` · [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/utils.py#L122-L130)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def chunk_list(items, size):

Return a list of chunks
:param items: List
:param size: int The number of items per chunk
:return: List
```

### train · generate_ctrlpts_weights

`csn-python-v2-a6d7152e8fd3fc54f1d7be2ca4ba8e004347b0fd3985bd67d08f2b5581858f63` · [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L139-L160)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def generate_ctrlpts_weights(ctrlpts):

Generates unweighted control points from weighted ones in 1-D.

This function

#. Takes in 1-D control points list whose coordinates are organized in (x*w, y*w, z*w, w) format
#. Converts the input control points list into (x, y, z, w) format
#. Returns the result

:param ctrlpts: 1-D control points (P)
:type ctrlpts: list
:return: 1-D weighted control points (Pw)
:rtype: list
```

### train · dict_replace

`csn-python-v2-447304229f6f40893c5ff70a9c71d8d6e3ccd617ef7b1e724da16e1b8a69f49a` · [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/utils.py#L206-L215)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def dict_replace(subject_dict, string):

Replace a dict map, key to its value in the stirng
:param subject_dict: dict
:param string: string
:return: string
```

### train · format_stack_frame

`csn-python-v2-24022adedb00c25ab71398e630561014af33b2877078685cc153a9917c444ee7` · [Pinned source](https://github.com/sernst/cauldron/blob/4086aec9c038c402ea212c79fe8bd0d27104f9cf/cauldron/render/stack.py#L37-L64)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def format_stack_frame(stack_frame, project: 'projects.Project') -> dict:

Formats a raw stack frame into a dictionary formatted for render 
templating and enriched with information from the currently open project.

:param stack_frame:
    A raw stack frame to turn into an enriched version for templating.
:param project:
    The currently open project, which is used to contextualize stack
    information with project-specific information.
:return:
    A dictionary containing the enriched stack frame data.
```

### train · coalesce

`csn-python-v2-43bc34471d5092731e1dd03afbc9bf89f4182016f49eb9047a535e76b115a902` · [Pinned source](https://github.com/petl-developers/petl/blob/1d33ca055f7e04e0d28a772041c9fd30c8d415d6/petl/util/misc.py#L126-L143)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def coalesce(*fields, **kwargs):

Return a function which accepts a row and returns the first non-missing
value from the specified fields. Intended for use with
:func:`petl.transform.basics.addfield`.
```

### train · get_attrib

`csn-python-v2-0e3152dd5096c31ba5c660204df048597bc8d72bfbbedcda62893d08df0b3d7a` · [Pinned source](https://github.com/rosenbrockc/fortpy/blob/1ed0757c52d549e41d9d44bdea68cb89529293a5/fortpy/utility.py#L2-L15)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_attrib(xml, name, tag=None, cast=str, default=None):

Returns the specified attribute from the XML element, raising a ValueError
if it is not availaible.

:arg xml: the XMLElement instance to get the attribute from.
:arg name: the name of the attribute in xml.attrib dictionary.
:arg tag: the name of the tag to display with the ValueError if the attribute is missing.
```

### train · getSelectedTab

`csn-python-v2-c840cc50270fb712745874f6256994ff6eac077022d6a544a67393be4cfc5402` · [Pinned source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/webnav.py#L164-L198)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def getSelectedTab(tabs, forURL):

Returns the tab that should be selected when the current
resource lives at C{forURL}.  Call me after L{setTabURLs}

@param tabs: sequence of L{Tab} instances
@param forURL: L{nevow.url.URL}

@return: L{Tab} instance
```

### train · parse_top_output

`csn-python-v2-f0a88a7682168fe4bf2e1dea9a49b53c20bfb0716f24e7a3c0231eb2b0132632` · [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/client/cli.py#L326-L346)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def parse_top_output(out):

Parses the output of the Docker CLI 'docker top <container>'. Note that if 'ps' output columns are modified and
'args' (for the command) is anywhere but in the last column, this will not parse correctly. However, the Docker API
produces wrong output in this case as well.
Returns a dictionary with entries 'Titles' and 'Processes' just like the Docker API would.

:param out: CLI output.
:type out: unicode | str
:return: Parsed result.
:rtype: dict
```

### train · count_protein_group_hits

`csn-python-v2-a24cb523a069fb94ad36f21c53487f5f9afc7f939ae95f23549a5dee51301cc4` · [Pinned source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/actions/mzidtsv/proteingrouping.py#L57-L68)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def count_protein_group_hits(lineproteins, groups):

Takes a list of protein accessions and a list of protein groups
content from DB. Counts for each group in list how many proteins
are found in lineproteins. Returns list of str amounts.
```

### train · primary_container_name

`csn-python-v2-309c1595dae68c4697d2e0329cad79adbcf206c5f2cd976798198932c7254322` · [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/client/docker_util.py#L57-L77)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def primary_container_name(names, default=None, strip_trailing_slash=True):

From the list of names, finds the primary name of the container. Returns the defined default value (e.g. the
container id or ``None``) in case it cannot find any.

:param names: List with name and aliases of the container.
:type names: list[unicode | str]
:param default: Default value.
:param strip_trailing_slash: As read directly from the Docker service, every container name includes a trailing
 slash. Set this to ``False`` if it is already removed.
:type strip_trailing_slash: bool
:return: Primary name of the container.
:rtype: unicode | str
```

### train · get_instance_volumes

`csn-python-v2-ec70df785b8e4075781c53ebbb6c7cf3a9f456f090447de98193d95c37898bc9` · [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/policy/utils.py#L81-L99)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_instance_volumes(instance_detail, check_names):

Extracts the mount points and mapped directories or names of a Docker container.

:param instance_detail: Result from a container inspection.
:type instance_detail: dict
:param check_names: Whether to check for named volumes.
:type check_names: bool
:return: Dictionary of volumes, with the destination (inside the container) as a key, and the source (external to
 the container) as values. If ``check_names`` is ``True``, the value contains the mounted volume name instead.
:rtype: dict[unicode | str, unicode | str]
```

### train · merge_dependency_paths

`csn-python-v2-ab41bffb1e9b7814cdf40d1d233926566e81f206a2eca6505834a0bc35a6d9f1` · [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/state/utils.py#L5-L35)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def merge_dependency_paths(item_paths):

Utility function that merges multiple dependency paths, as far as they share dependencies. Paths are evaluated
and merged in the incoming order. Later paths that are independent, but share some dependencies, are shortened
by these dependencies. Paths that are contained in another entirely are discarded.

:param item_paths: List or tuple of items along with their dependency path.
:type item_paths: collections.Iterable[(Any, list[Any])]
:return: List of merged or independent paths.
:rtype: list[(Any, list[Any])]
```

### train · valid_index

`csn-python-v2-f3ef3fd7da2dd2bedefacad4eaedda11b13972cea5795c7d2cc82cee9afcce48` · [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_array.py#L347-L376)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def valid_index(index, shape) -> tuple:

Get a valid index for a broadcastable shape.

Parameters
----------
index : tuple
    Given index.
shape : tuple of int
    Shape.

Returns
-------
tuple
    Valid index.
```

### validation · hms_str_to_tuple

`csn-python-v2-4baee21fa228cc3538755c59e458bd9e2476ff33a7e9c2f0446afe337a9083e1` · [Pinned source](https://github.com/waqasbhatti/astrobase/blob/2922a14619d183fb28005fa7d02027ac436f2265/astrobase/coordutils.py#L150-L175)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def hms_str_to_tuple(hms_string):

Converts a string of the form HH:MM:SS or HH MM SS to a tuple of the form
(HH, MM, SS).

Parameters
----------

hms_string : str
    A RA coordinate string of the form 'HH:MM:SS.sss' or 'HH MM SS.sss'.

Returns
-------

tuple
    A three element tuple is returned (HH, MM, SS.ssss...)
```

### validation · keplermag_to_sdssr

`csn-python-v2-4c847ecd37374fbf694463dacc12068d32b8781994c4418e996b44489c862ca9` · [Pinned source](https://github.com/waqasbhatti/astrobase/blob/2922a14619d183fb28005fa7d02027ac436f2265/astrobase/astrokep.py#L138-L165)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def keplermag_to_sdssr(keplermag, kic_sdssg, kic_sdssr):

Converts magnitude measurements in Kepler band to SDSS r band.

Parameters
----------

keplermag : float or array-like
    The Kepler magnitude value(s) to convert to fluxes.

kic_sdssg,kic_sdssr : float or array-like
    The SDSS g and r magnitudes of the object(s) from the Kepler Input
    Catalog. The .llc.fits MAST light curve file for a Kepler object
    contains these values in the FITS extension 0 header.

Returns
-------

float or array-like
    SDSS r band magnitude(s) converted from the Kepler band magnitude.
```

### validation · doc

`csn-python-v2-7d864d585e8cb645d827d9fdc1214d63fdc56cebfe53344f533fdb064c16cf07` · [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/commands/utils.py#L4-L28)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def doc(func):

    Find the message shown when someone calls the help command

Parameters
----------
func : function
    the function

Returns
-------
str
    The help message for this command
```

### validation · sample

`csn-python-v2-e0fcdfb95025d3782a8d36677122ff075e733619fc689db67e0b40a406bcab72` · [Pinned source](https://github.com/peri-source/peri/blob/61beed5deaaf978ab31ed716e8470d86ba639867/peri/states.py#L20-L44)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def sample(field, inds=None, slicer=None, flat=True):

Take a sample from a field given flat indices or a shaped slice

Parameters
-----------
inds : list of indices
    One dimensional (raveled) indices to return from the field

slicer : slice object
    A shaped (3D) slicer that returns a section of image

flat : boolean
    Whether to flatten the sampled item before returning
```

### validation · get_args

`csn-python-v2-375914001741f528e1cef03e732598635626ef65901d1a27ec91328cc4c253d4` · [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/utils.py#L149-L171)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_args(func, skip=0):

    Hackish way to get the arguments of a function

Parameters
----------
func : callable
    Function to get the arguments from
skip : int, optional
    Arguments to skip, defaults to 0 set it to 1 to skip the
    ``self`` argument of a method.

Returns
-------
tuple
    Function's arguments
```

### validation · get_suggested_filename

`csn-python-v2-0a07191ad807008d7896db6cf3acd20d7a94aa1a6d657e1481323aa57bf335d5` · [Pinned source](https://github.com/thebigmunch/gmusicapi-wrapper/blob/8708683cd33955def1378fc28319ef37805b851d/gmusicapi_wrapper/utils.py#L304-L323)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_suggested_filename(metadata):

Generate a filename for a song based on metadata.

Parameters:
        metadata (dict): A metadata dict.

Returns:
        A filename.
```

### validation · parse_token

`csn-python-v2-2bc8a8461f4a042760f65503adef24d3ba636b2bbcc624bc1951e85604de4d5c` · [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/oauth_dance.py#L152-L169)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def parse_token(response):

parse the responses containing the tokens

Parameters
----------
response : str
    The response containing the tokens

Returns
-------
dict
    The parsed tokens
```

### validation · permission_check

`csn-python-v2-72809112020752904e777f6623e47c21fe53dbf888eb99581a007c8629db35e4` · [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/commands/utils.py#L31-L66)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def permission_check(data, command_permissions, command=None, permissions=None):

    Check the permissions of the user requesting a command

Parameters
----------
data : dict
    message data
command_permissions : dict
    permissions of the command, contains all the roles as key and users
    with these permissions as values
command : function
    the command that is run
permissions : tuple or list
    a list of permissions for the command

Returns
-------
bool
    True if the user has the right permissions, False otherwise
```

### validation · pretty_eta

`csn-python-v2-0dc922c9376f46bc75064f92511fe4be635880db58fa484682e032a149dada46` · [Pinned source](https://github.com/openai/baselines/blob/3301089b48c42b87b396e246ea3f56fa4bfc9678/baselines/common/misc_util.py#L65-L104)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def pretty_eta(seconds_left):

Print the number of seconds in human readable format.

Examples:
2 days
2 hours and 37 minutes
less than a minute

Paramters
---------
seconds_left: int
    Number of seconds to be converted to the ETA
Returns
-------
eta: str
    String representing the pretty ETA.
```

### validation · get_shared_secret

`csn-python-v2-e7e00b0184703e6ab162ab71c4e0058d0ff89258f5f43028319a9aff55da8ad1` · [Pinned source](https://github.com/xeroc/python-graphenelib/blob/8bb5396bc79998ee424cf3813af478304173f3a6/graphenebase/memo.py#L18-L37)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_shared_secret(priv, pub):

Derive the share secret between ``priv`` and ``pub``

:param `Base58` priv: Private Key
:param `Base58` pub: Public Key
:return: Shared secret
:rtype: hex

The shared secret is generated such that::

    Pub(Alice) * Priv(Bob) = Pub(Bob) * Priv(Alice)
```

### validation · dms_str_to_tuple

`csn-python-v2-c8777e2387beb08267c491c70f647fd5d7dae4a375ee725c9aac9ef67813e463` · [Pinned source](https://github.com/waqasbhatti/astrobase/blob/2922a14619d183fb28005fa7d02027ac436f2265/astrobase/coordutils.py#L179-L210)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: unresolved.
Issues: Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def dms_str_to_tuple(dms_string):

Converts a string of the form [+-]DD:MM:SS or [+-]DD MM SS to a tuple of
the form (sign, DD, MM, SS).

Parameters
----------

dms_string : str
    A declination coordinate string of the form '[+-]DD:MM:SS.sss' or
    '[+-]DD MM SS.sss'. The sign in front of DD is optional. If it's not
    there, this function will assume that the coordinate string is a
    positive value.

Returns
-------

tuple
    A four element tuple of the form: (sign, DD, MM, SS.ssss...).
```

## ACCEPT_CANDIDATE

### train · area

`csn-python-v2-bb7fbc2c7188fc1b352483ba89188360bdec2c8ca142c0834b21eb60eabdef5e` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/polygon.py#L12-L23)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def area(p):

Area of a polygone

:param p: list of the points taken in any orientation,
          p[0] can differ from p[-1]
:returns: area
:complexity: linear
```

### train · rectangles_from_histogram

`csn-python-v2-fbd649aec782f3dd8f365f3414f663d8e49a09b225aa99e291b9e5766f66febc` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/rectangles_from_histogram.py#L8-L28)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def rectangles_from_histogram(H):

Largest Rectangular Area in a Histogram

:param H: histogram table
:returns: area, left, height, right, rect. is [0, height] * [left, right)
:complexity: linear
```

### train · min_scalar_prod

`csn-python-v2-492cdb186d1f12e1cb9c889a49a8a68bab221e8fd56e1ff48eeb52144a35efba` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/scalar.py#L8-L18)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def min_scalar_prod(x, y):

Permute vector to minimize scalar product

:param x:
:param y: x, y are vectors of same size
:returns: min sum x[i] * y[sigma[i]] over all permutations sigma
:complexity: O(n log n)
```

### train · parse_prefix

`csn-python-v2-28f417a0ff092f6a4a58b94034d722e004f76ad510f7d92c692adfb08404e11b` · [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/ipv6.py#L136-L154)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def parse_prefix(prefix, default_length=128):

Splits the given IP prefix into a network address and a prefix length.
If the prefix does not have a length (i.e., it is a simple IP address),
it is presumed to have the given default length.

:type  prefix: string
:param prefix: An IP mask.
:type  default_length: long
:param default_length: The default ip prefix length.
:rtype:  string, int
:return: A tuple containing the IP address and prefix length.
```

### train · knapsack2

`csn-python-v2-bcb120eca1462e55cec7df9e86e92473b4fcd585d53ab173cdbffa815f10f208` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/knapsack.py#L45-L83)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def knapsack2(p, v, cmax):

Knapsack problem: select maximum value set of items if total size not more than capacity.
alternative implementation with same behavior.

:param p: table with size of items
:param v: table with value of items
:param cmax: capacity of bag
:requires: number of items non-zero
:returns: value optimal solution, list of item indexes in solution
:complexity: O(n * cmax), for n = number of items
```

### train · anagrams

`csn-python-v2-cd4353f2cbd464b4eb69f9f21d9bf9d2539e53362300ce511fe92f510bb0457b` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/anagrams.py#L9-L32)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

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

### train · cut_nodes_edges

`csn-python-v2-9f58be1b7602171660b5dc23014e46e20ad91945105a7af3c1e38b15b4b8898f` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/biconnected_components.py#L10-L62)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def cut_nodes_edges(graph):

Bi-connected components

:param graph: undirected graph. in listlist format. Cannot be in listdict format.
:returns: a tuple with the list of cut-nodes and the list of cut-edges
:complexity: `O(|V|+|E|)`
```

### train · next_permutation

`csn-python-v2-d9843d9e4bb05b20e4bc0eecfb9883dad35c215c272c5eccb6fe17bb85a1500a` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/next_permutation.py#L11-L36)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def next_permutation(tab):

find the next permutation of tab in the lexicographical order

:param tab: table with n elements from an ordered set
:modifies: table to next permutation
:returns: False if permutation is already lexicographical maximal
:complexity: O(n)
```

### train · intervals_union

`csn-python-v2-8f16a4fcc5623dabb3327a52af0d83c54ddce8d4c5467b9ce18638a951577dba` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/intervals_union.py#L8-L29)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def intervals_union(S):

Union of intervals

:param S: list of pairs (low, high) defining intervals [low, high)
:returns: ordered list of disjoint intervals with the same union as S
:complexity: O(n log n)
```

### train · longest_common_subsequence

`csn-python-v2-67fb0d58dc8445b95fd8340a8f65ff58a3bccef63de3c777bbaeec7f5560e217` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/longest_common_subsequence.py#L8-L40)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def longest_common_subsequence(x, y):

Longest common subsequence

Dynamic programming

:param x:
:param y: x, y are lists or strings
:returns: longest common subsequence in form of a string
:complexity: `O(|x|*|y|)`
```

### train · permutation_rank

`csn-python-v2-ca1142560fb182891e25c3f3a231d7ff17afc2374953c6f92339b0fc7b2027ed` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/permutation_rank.py#L7-L26)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def permutation_rank(p):

Given a permutation of {0,..,n-1} find its rank according to lexicographical order

:param p: list of length n containing all integers from 0 to n-1
:returns: rank between 0 and n! -1
:beware: computation with big numbers
:complexity: `O(n^2)`
```

### train · tarjan

`csn-python-v2-d3cc296bade6a539d16501a99f221f9bf412a6c0bd7fb7201befe86766d453d0` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L55-L104)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def tarjan(graph):

Strongly connected components by Tarjan, iterative implementation

:param graph: directed graph in listlist format, cannot be listdict
:returns: list of lists for each component
:complexity: linear
```

### train · filter_list_by_indices

`csn-python-v2-f701e2be3662314fa91dffb31ee1c8647e4876ef25726c8cc0622b5df91c1858` · [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L646-L657)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def filter_list_by_indices(lst, indices):

Return a modified list containing only the indices indicated.

Args:
    lst: Original list of values
    indices: List of indices to keep from the original list

Returns:
    list: Filtered list of values
```

### train · maximum_border_length

`csn-python-v2-3bb2f61ab5095bfe6e70fa938cfa4abc6b779c2f3a623ba1438191b046ee6af5` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/knuth_morris_pratt.py#L10-L26)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def maximum_border_length(w):

Maximum string borders by Knuth-Morris-Pratt

:param w: string
:returns: table f such that f[i] is the longest border length of w[:i + 1]
:complexity: linear
```

### train · matrix_mult_opt_order

`csn-python-v2-9991613bbe04e1f9258a406173c7383fc4dfd8e724bc4b65519aaf58037bb36c` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/matrix_chain_mult.py#L9-L32)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def matrix_mult_opt_order(M):

Matrix chain multiplication optimal order

:param M: list of matrices
:returns: matrices opt, arg, such that opt[i][j] is the optimal number of
          operations to compute M[i] * ... * M[j] when done in the order
          (M[i] * ... * M[k]) * (M[k + 1] * ... * M[j]) for k = arg[i][j]
:complexity: :math:`O(n^2)`
```

### train · find_cycle

`csn-python-v2-2b8ee86a42abc87e26f02c7b842df2d137c3f5638e591b146863085c7687fde3` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L110-L136)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def find_cycle(graph):

find a cycle in an undirected graph

:param graph: undirected graph in listlist or listdict format
:returns: list of vertices in a cycle or None
:complexity: `O(|V|+|E|)`
```

### train · split_list_by_n

`csn-python-v2-4c85c1818f673a95cb525da46f6f42b40ff9bd1aacc177adfcea0d66c6c9f0ad` · [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L723-L735)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def split_list_by_n(l, n):

Split a list into lists of size n.

Args:
    l: List of stuff.
    n: Size of new lists.

Returns:
    list: List of lists each of size n derived from l.
```

### train · eulerian_tour_directed

`csn-python-v2-2d1af5db67c15338505295355c62c4a0baf346774c503b62cf256faea58bd882` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/eulerian_tour.py#L41-L63)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def eulerian_tour_directed(graph):

Eulerian tour on a directed graph

:param graph: directed graph in listlist format, cannot be listdict
:assumes: graph is eulerian
:returns: eulerian cycle as a vertex list
:complexity: `O(|V|+|E|)`
```

### train · format_max_width

`csn-python-v2-f86a78ebaeaf128d9250ce57fbbe182a8337b85416c98d9dc596e437f4cbfafd` · [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L224-L298)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def format_max_width(text, max_width=None, **kwargs):

Takes a string and formats it to a max width seperated by carriage
returns

args:
    max_width: the max with for a line

kwargs:
    indent: the number of spaces to add to the start of each line
    prepend: text to add to the start of each line
```

### train · matrix_to_listlist

`csn-python-v2-6313b1931ab4139f17a8dceb74960f4f18da7e5ddaca0c2fd6c9d0d8e812b355` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L223-L238)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def matrix_to_listlist(weight):

transforms a squared weight matrix in a adjacency table of type listlist
encoding the directed graph corresponding to the entries of the matrix
different from None

:param weight: squared weight matrix, weight[u][v] != None iff arc (u,v) exists
:complexity: linear
:returns: the unweighted directed graph in the listlist representation,
                   listlist[u] contains all v for which arc (u,v) exists.
```

### train · conv_to_float

`csn-python-v2-b5b51e0ba5d40fd2e4326e7249dca9d5afea6be98c15e1cfd6bb6f73d27cee8c` · [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L854-L874)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def conv_to_float(indata, inf_str=''):

Try to convert an arbitrary string to a float. Specify what will be replaced with "Inf".

Args:
    indata (str): String which contains a float
    inf_str (str): If string contains something other than a float, and you want to replace it with float("Inf"), 
        specify that string here.

Returns:
    float: Converted string representation
```

### train · normalize_ip

`csn-python-v2-68f6021002dc2f1293270f2fa7eeefdb321473dfa09407ccfbf0961938626dc8` · [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/ipv4.py#L72-L86)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def normalize_ip(ip):

Transform the address into a fixed-length form, such as::

    192.168.0.1 -> 192.168.000.001

:type  ip: string
:param ip: An IP address.
:rtype:  string
:return: The normalized IP.
```

### train · make_triple

`csn-python-v2-a8538705b1a1be3c22c3290405a5f428576662cd27b895336d4d9635448e15d2` · [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/baseutilities.py#L277-L288)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def make_triple(sub, pred, obj):

Takes a subject predicate and object and joins them with a space
    in between

Args:
    sub -- Subject
    pred -- Predicate
    obj  -- Object
Returns
    str
    
```

### train · subset_sum

`csn-python-v2-1223e7eab924f7e1ce0e692885fb815f4203f556848b55c44e4eb6c61eb13390` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum.py#L8-L21)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def subset_sum(x, R):

Subsetsum

:param x: table of non negative values
:param R: target value
:returns bool: True if a subset of x sums to R
:complexity: O(n*R)
```

### train · eratosthene

`csn-python-v2-67ff7a04eb73d1420440a23d409562d460ded0921eca4e57927d1e82060ab44b` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/primes.py#L9-L24)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def eratosthene(n):

Prime numbers by sieve of Eratosthene

:param n: positive integer
:assumes: n > 2
:returns: list of prime numbers <n
:complexity: O(n loglog n)
```

### train · manacher

`csn-python-v2-153834876e30674fcc9eeba46727af53883f02da1b74e8d7c5e35aadfc213343` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/manacher.py#L24-L51)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def manacher(s):

Longest palindrome in a string by Manacher

:param s: string
:requires: s is not empty
:returns: i,j such that s[i:j] is the longest palindrome in s
:complexity: O(len(s))
```

### train · dictdict_to_listdict

`csn-python-v2-048222370aa2ab5af0dcf5f4ebbd68c4d4245978a6b51b2b11a85a2a96b756f7` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L275-L294)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def dictdict_to_listdict(dictgraph):

Transforms a dict-dict graph representation into a
adjacency dictionary representation (list-dict)

:param dictgraph: dictionary mapping vertices to dictionary
       such that dictgraph[u][v] is weight of arc (u,v)
:complexity: linear
:returns: tuple with graph (listdict), name_to_node (dict), node_to_name (list)
```

### train · make_flow_labels

`csn-python-v2-de06ab139f467837fa6332f510ea384b58f05fb7311aebefe7cb5ab6f8ee63e6` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L320-L336)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def make_flow_labels(graph, flow, capac):

Generate arc labels for a flow in a graph with capacities.

:param graph: adjacency list or adjacency dictionary
:param flow:  flow matrix or adjacency dictionary
:param capac: capacity matrix or adjacency dictionary
:returns: listdic graph representation, with the arc label strings
```

### train · extract_path

`csn-python-v2-0585eb56a92e9b514d7935e559a1958dfe47b83ff6b0d715ab0dee4e37d97d79` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L300-L314)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def extract_path(prec, v):

extracts a path in form of vertex list from source to vertex v
   given a precedence table prec leading to the source

:param prec: precedence table of a tree
:param v: vertex on the tree
:returns: path from root to v, in form of a list
:complexity: linear
```

### train · bellman_ford

`csn-python-v2-b625354b797e28276292b13e477c97070e44e1510c5790bb44069d05a0d239d4` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/bellman_ford.py#L8-L35)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def bellman_ford(graph, weight, source=0):

Single source shortest paths by Bellman-Ford

:param graph: directed graph in listlist or listdict format
:param weight: can be negative.
               in matrix format or same listdict graph
:returns: distance table, precedence table, bool
:explanation: bool is True if a negative circuit is
              reachable from the source, circuits
              can have length 2.
:complexity: `O(|V|*|E|)`
```

### train · kuhn_munkres

`csn-python-v2-3744f6c664f5ffe0b633e6944878d1533498917c5388ed5f0d498db85994a68d` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/kuhn_munkres.py#L42-L104)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def kuhn_munkres(G, TOLERANCE=1e-06):

Maximum profit bipartite matching by Kuhn-Munkres

:param G: weight matrix where G[u][v] is the weight of edge (u,v),
:param TOLERANCE: a value with absolute value below tolerance
                  is considered as being zero.
                  If G consists of integer or fractional values
                  then TOLERANCE can be chosen 0.
:requires: graph (U,V,E) is complete bi-partite graph with len(U) <= len(V).
           float('-inf') or float('inf') entries in G
           are allowed but not None.
:returns: matching table from U to V, value of matching
:complexity: :math:`O(|U|^2 |V|)`
```

### train · replace

`csn-python-v2-530dc92dc668724c2298c450aa99688f19f9de6e59bb3af29b5f3c9216fe3eeb` · [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/string.py#L27-L41)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def replace(scope, strings, source, dest):

Returns a copy of the given string (or list of strings) in which all
occurrences of the given source are replaced by the given dest.

:type  strings: string
:param strings: A string, or a list of strings.
:type  source: string
:param source: What to replace.
:type  dest: string
:param dest: What to replace it with.
:rtype:  string
:return: The resulting string, or list of strings.
```

### train · ternary_search

`csn-python-v2-3d16eac5c0f7ad75ec7032477da27fd297d59fc130053e813cc508caa86ac72b` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/binary_search.py#L108-L125)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def ternary_search(f, lo, hi, gap=1e-10):

Ternary maximum search for a bitonic function

:param f: boolean bitonic function (increasing then decreasing, not necessarily strictly)
:param int lo:
:param int hi: with hi >= lo
:param float gap:
:returns: value x in [lo,hi] maximizing f(x),
         x is computed up to some precision
:complexity: `O(log((hi-lo)/gap))`
```

### train · rectangles_from_points

`csn-python-v2-5ab915db26d8c13bce05b09f01302db775bfc3146643d95c52e9c279f7ff35e2` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/rectangles_from_points.py#L8-L29)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def rectangles_from_points(S):

How many rectangles can be formed from a set of points

:param S: list of points, as coordinate pairs
:returns: the number of rectangles
:complexity: :math:`O(n^2)`
```

### train · to_multiregion

`csn-python-v2-eb2f7f0c0d0a399a9565450517d4a085151f4bcb147f067666a426a77314a889` · [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/pipeline/shared.py#L261-L272)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def to_multiregion(region):

Convert a single region or multiple region specification into multiregion list.

If a single region (chrom, start, end), returns [(chrom, start, end)]
otherwise returns multiregion.
```

### train · force_string

`csn-python-v2-85df185c9d1e91d3668b0b11ae46b6d0af7644f7d7666a5811e90cd5f2377a0f` · [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L660-L678)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def force_string(val=None):

Force a string representation of an object

Args:
    val: object to parse into a string

Returns:
    str: String representation
```

### train · windows_k_distinct

`csn-python-v2-d5921a4b910a8673090eca699b62db2a85259fedff4e31c7d7a9d1cac3df53d7` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/windows_k_distinct.py#L8-L30)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def windows_k_distinct(x, k):

Find all largest windows containing exactly k distinct elements

:param x: list or string
:param k: positive integer
:yields: largest intervals [i, j) with len(set(x[i:j])) == k
:complexity: `O(|x|)`
```

### validation · unflatten

`csn-python-v2-7156f7486fe3f3ee73e8baad8759d0c8ccb5e7b834305f02bc65e1d30109f424` · [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/flatten.py#L51-L85)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def unflatten(master):

:param dict master: a multilevel dictionary
:return: a unflattened dictionary
:rtype: dict

Unflattens a single-level dictionary a multilevel into one so that::

    {'foo.bar.a': 1,
     'foo.bar.b': True,
     'foo.bar.a': 1,
     }

would become::

    {'foo':
        {'bar':
           {
               'a': 1,
               'b': True,
               'c': 'hello',
            },
        },
    }
```

### validation · flatten

`csn-python-v2-ed9f3453425c7c30a1addc726dd80268defb108c9260db18c600da43f3bcd97e` · [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/flatten.py#L1-L48)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def flatten(master):

:param dict master: a multilevel dictionary
:return: a flattened dictionary
:rtype: dict

Flattens a multilevel dictionary into a single-level one so that::

    {'foo':
        {'bar':
           {
               'a': 1,
               'b': True,
               'c': 'hello',
            },
        },
    }

would become::

    {'foo.bar.a': 1,
     'foo.bar.b': True,
     'foo.bar.a': 1,
     }

You can mix and match both input (hierarchical) and output (dotted) formats
in the input without problems - and if you call flatten more than once, it
has no effect.
```

### validation · to_triplets

`csn-python-v2-623814372b446bc14b8a51d6b56a13f37705881ed95ca58b3b47cfb64a2267ce` · [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/colors/make.py#L76-L94)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def to_triplets(colors):

Coerce a list into a list of triplets.

If `colors` is a list of lists or strings, return it as is.  Otherwise,
divide it into tuplets of length three, silently discarding any extra
elements beyond a multiple of three.
```

### validation · histogram

`csn-python-v2-7b649512bed4e0785f51045cc45f428762972f7804a5e35e837f0837429e418c` · [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L432-L443)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def histogram(values, mode=0, bin_function=None):

Return a list of (value, count) pairs, summarizing the input values.
Sorted by increasing value, or if mode=1, by decreasing count.
If bin_function is given, map it over values first.
```

### train · gamma

`csn-python-v2-c3912c49f45b0c9b991a915edf9bbab42a054e3aae6377915de7acdb0f284c58` · [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/unmerged/rpache/functions_lib.py#L252-L285)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def gamma(ranks_list1, ranks_list2):

Goodman and Kruskal's gamma correlation coefficient
:param ranks_list1: a list of ranks (integers)
:param ranks_list2: a second list of ranks (integers) of equal length with corresponding entries
:return: Gamma correlation coefficient (rank correlation ignoring ties)
```

### train · generate_func_call

`csn-python-v2-009b19dd2eb90a9ecfe995f57ceede543bd2f42f7c0e3b378556368b5371ac36` · [Pinned source](https://github.com/dropbox/stone/blob/2e95cbcd1c48e05cca68c919fd8d24adec6b0f58/stone/backends/python_types.py#L1205-L1225)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def generate_func_call(name, args=None, kwargs=None):

Generates code to call a function.

Args:
    name (str): The function name.
    args (list[str]): Each positional argument.
    kwargs (list[tuple]): Each tuple is (arg: str, value: str). If
        value is None, then the keyword argument is omitted. Otherwise,
        if the value is not a string, then str() is called on it.

Returns:
    str: Code to call a function.
```

### train · select_nodeids

`csn-python-v2-fc979dea6ed1df9ffb97fac15d466e0ad9be9b17be28087f75f2653755e3124b` · [Pinned source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L12-L37)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def select_nodeids(xmrs, iv=None, label=None, pred=None):

Return the list of matching nodeids in *xmrs*.

Nodeids in *xmrs* match if their corresponding
:class:`~delphin.mrs.components.ElementaryPredication` object
matches its `intrinsic_variable` to *iv*, `label` to *label*,
and `pred` to *pred*. The *iv*, *label*, and *pred* filters are
ignored if they are `None`.

Args:
    xmrs (:class:`~delphin.mrs.xmrs.Xmrs`): semantic structure to
        query
    iv (str, optional): intrinsic variable to match
    label (str, optional): label to match
    pred (str, :class:`~delphin.mrs.components.Pred`, optional):
        predicate to match
Returns:
    list: matching nodeids
```

### train · describe_list_indices

`csn-python-v2-86119254f9234bec73b998f9cbcf9b7f82bc560a5f25f25f177b7226bb91c915` · [Pinned source](https://github.com/MIT-LCP/wfdb-python/blob/cc8c9e9e44f10af961b7a9d8ae03708b31ac8a8c/wfdb/io/_signal.py#L1766-L1795)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def describe_list_indices(full_list):

Parameters
----------
full_list : list
    The list of items to order and

Returns
-------
unique_elements : list
    A list of the unique elements of the list, in the order in which
    they first appear.
element_indices : dict
    A dictionary of lists for each unique element, giving all the
    indices in which they appear in the original list.
```

### train · bbox_vert_aligned

`csn-python-v2-410e154a3bd428904401c93db815146e2631c2c3e7d3bfdb2cbe255b6b656633` · [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/utils/utils_visual.py#L59-L72)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def bbox_vert_aligned(box1, box2):

Returns true if the horizontal center point of either span is within the
horizontal range of the other
```

### train · val_to_mrc

`csn-python-v2-15899fb70a28224e2d447f06f3c33457d023fb2f303f63463aae6937517a0add` · [Pinned source](https://github.com/WebarchivCZ/WA-KAT/blob/16d064a3a775dc1d2713debda7847ded52dd2a06/src/wa_kat/convertors/mrc.py#L116-L133)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def val_to_mrc(code, val):

Convert one single `val` to MRC.

This function may be used for control fields in MARC records.

Args:,
    code (str): Code of the field.
    val (str): Value of the field.

Returns:
    str: Correctly padded MRC line with field.
```

### train · path_pieces

`csn-python-v2-db0b7c5d7129db76fa4f1994b3db17c65ef3bf1379ab7c2a9a8d881513912265` · [Pinned source](https://github.com/Autodesk/aomi/blob/84da2dfb0424837adf9c4ddc1aa352e942bb7a4a/aomi/helpers.py#L131-L137)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def path_pieces(vault_path):

Will return a two part tuple comprising of the vault path
and the key with in the stored object
```

### train · split_stable_id

`csn-python-v2-c79a9d9ca438de0fedb1211a9c1ffdda4cd77af858044a9f025034946781b251` · [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/parser/models/utils.py#L20-L34)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def split_stable_id(stable_id):

Split stable id, returning:

    * Document (root) stable ID
    * Context polymorphic type
    * Character offset start, end *relative to document start*

Returns tuple of four values.
```

### train · parse_range_pairs

`csn-python-v2-bbb56f48c5df878d0e940cfd4bbb7bc985ce1c9fae530fecb916a38c46bf0553` · [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/general/strutil.py#L22-L33)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def parse_range_pairs(s, range_separator='-', convert_to_tuple=True):

Based on parse_range but instead returns a list of lists with the ranges. A single index n is returned as a range (n, n)
whereas a range m-n is returned as (m, n) if m <= n, else (n, m).
```

### train · santalucia98_corrections

`csn-python-v2-f24a6e5eded2bbb38e13c630befbcf3f5c1a5b583397ec7de544fd1c67c2fe1e` · [Pinned source](https://github.com/klavinslab/coral/blob/17f59591211562a59a051f474cd6cecba4829df9/coral/analysis/_sequence/melting_temp.py#L196-L225)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def santalucia98_corrections(seq, pars_error):

Sum corrections for SantaLucia '98 method (unified parameters).

:param seq: sequence for which to calculate corrections.
:type seq: str
:param pars_error: dictionary of error corrections
:type pars_error: dict
:returns: Corrected delta_H and delta_S parameters
:rtype: list of floats
```

### train · get_measurements

`csn-python-v2-dd630cfa974181ab6aa75787f49da445b4e6572c6892eaf2157ebb43e2bf4791` · [Pinned source](https://github.com/PolyJIT/benchbuild/blob/9ad2ec54d96e97b642b1f06eddcbad9ba7aeaf58/benchbuild/likwid.py#L126-L152)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_measurements(region, core_info, data, extra_offset=0):

Get the complete measurement info from likwid's region info.

Args:
    region: The region we took a measurement in.
    core_info: The core information.
    data: The raw data.
    extra_offset (int): default = 0

Returns (list((region, metric, core, value))):
    A list of measurement tuples, a tuple contains the information about
    the region, the metric, the core and the actual value.
```

### train · tokenize_akkadian_signs

`csn-python-v2-6282e810ff3ec6c4810f2e7592bcd1e6e665ba28cc95bd58144b1901d26e6843` · [Pinned source](https://github.com/cltk/cltk/blob/ed9c025b7ec43c949481173251b70e05e4dffd27/cltk/tokenize/word.py#L158-L232)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def tokenize_akkadian_signs(word):

Takes tuple (word, language) and splits the word up into individual
sign tuples (sign, language) in a list.

input: ("{gisz}isz-pur-ram", "akkadian")
output: [("gisz", "determinative"), ("isz", "akkadian"),
("pur", "akkadian"), ("ram", "akkadian")]

:param: tuple created by word_tokenizer2
:return: list of tuples: (sign, function or language)
```

### train · get_spec_list

`csn-python-v2-7511c998b5175015764db7882312636e5191f9a0f216051f77aa34efaae5cb88` · [Pinned source](https://github.com/PlaidWeb/Publ/blob/ce7893632ddc3cb70b4978a41ffd7dd06fa13565/publ/image/__init__.py#L235-L247)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_spec_list(image_specs, container_args):

Given a list of specs and a set of container args, return a tuple of
the final container argument list and the original list size 
```

### train · create_primes

`csn-python-v2-251a4a7100d39324211900d2a2f515c3f84fe8e41995f25b67f9aef15a47f974` · [Pinned source](https://github.com/jonathf/chaospy/blob/25ecfa7bf5608dc10c0b31d142ded0e3755f5d74/chaospy/distributions/sampler/sequences/primes.py#L17-L48)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def create_primes(threshold):

Generate prime values using sieve of Eratosthenes method.

Args:
    threshold (int):
        The upper bound for the size of the prime values.

Returns (List[int]):
    All primes from 2 and up to ``threshold``.
```

### train · dict_fields

`csn-python-v2-db55d23ee7b475287c1beb137ad2e891f2d7bfa4d530121b4c88d953ab813667` · [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/search/esmappings.py#L332-L352)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def dict_fields(obj, parent=[]):

reads a dictionary and returns a list of fields cojoined with a dot
notation

args:
    obj: the dictionary to parse
    parent: name for a parent key. used with a recursive call
```

### train · match_config

`csn-python-v2-c4b8861744c9ce92f1a3a45234c00dbe594337a48cd0a71c6785c5882e89b177` · [Pinned source](https://github.com/coldfix/udiskie/blob/804c9d27df6f7361fec3097c432398f2d702f911/udiskie/config.py#L159-L174)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def match_config(filters, device, kind, default):

Matches devices against multiple :class:`DeviceFilter`s.

:param list filters: device filters
:param Device device: device to be mounted
:param str kind: value kind
:param default: default value
:returns: value of the first matching filter
```

### train · topological_order_dfs

`csn-python-v2-74cd24d5421aae1df93de6bce0378aacc8c3f9db56c91dcd800ba8bb89278633` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/topological_order.py#L8-L34)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def topological_order_dfs(graph):

Topological sorting by depth first search

:param graph: directed graph in listlist format, cannot be listdict
:returns: list of vertices in order
:complexity: `O(|V|+|E|)`
```

### train · line_line_intersect

`csn-python-v2-d6a636e515619d27f8e9133e7813ae4603e49e70a3e8cdd72023998529ed4d2b` · [Pinned source](https://github.com/geophysics-ubonn/crtomo_tools/blob/27c3e21a557f8df1c12455b96c4c2e00e08a5b4a/src/grid_extralines_gen_decouplings.py#L116-L137)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def line_line_intersect(x, y):

Compute the intersection point of two lines

Parameters
----------
x = x4 array: x1, x2, x3, x4
y = x4 array: y1, y2, y3, y4
line 1 is defined by p1,p2
line 2 is defined by p3,p4

Returns
-------
Ix: x-coordinate of intersection
Iy: y-coordinate of intersection
```

### train · index_labels

`csn-python-v2-3d9b84e09479d7df6cf6351dca41241e94631f8a432ae03d0f4b5d1029072139` · [Pinned source](https://github.com/craffel/mir_eval/blob/f41c8dafaea04b411252a516d1965af43c7d531b/mir_eval/util.py#L13-L52)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def index_labels(labels, case_sensitive=False):

Convert a list of string identifiers into numerical indices.

Parameters
----------
labels : list of strings, shape=(n,)
    A list of annotations, e.g., segment or chord labels from an
    annotation file.

case_sensitive : bool
    Set to True to enable case-sensitive label indexing
    (Default value = False)

Returns
-------
indices : list, shape=(n,)
    Numerical representation of ``labels``
index_to_label : dict
    Mapping to convert numerical indices back to labels.
    ``labels[i] == index_to_label[indices[i]]``
```

### train · doc_unwrap

`csn-python-v2-e06048194facf317723f605237fc3039b9d68d82bc099e43a3769bcee6246bf2` · [Pinned source](https://github.com/dropbox/stone/blob/2e95cbcd1c48e05cca68c919fd8d24adec6b0f58/stone/ir/data_types.py#L524-L547)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def doc_unwrap(raw_doc):

Applies two transformations to raw_doc:
1. N consecutive newlines are converted into N-1 newlines.
2. A lone newline is converted to a space, which basically unwraps text.

Returns a new string, or None if the input was None.
```

### train · to_long_format

`csn-python-v2-8598c1e554c15e343a0a51ce855201e83da68c1ce1ec4f7c4c0f101e0ad5f1a3` · [Pinned source](https://github.com/CamDavidsonPilon/lifelines/blob/bdf6be6f1d10eea4c46365ee0ee6a47d8c30edf8/lifelines/utils/__init__.py#L1098-L1120)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def to_long_format(df, duration_col):

This function converts a survival analysis DataFrame to a lifelines "long" format. The lifelines "long"
format is used in a common next function, ``add_covariate_to_timeline``.

Parameters
----------
df: DataFrame
    a DataFrame in the standard survival analysis form (one for per observation, with covariates, duration and event flag)
duration_col: string
    string representing the column in df that represents the durations of each subject.

Returns
-------
long_form_df: DataFrame
    A DataFrame with new columns. This can be fed into `add_covariate_to_timeline`

See Also
--------
to_episodic_format
add_covariate_to_timeline
```

### train · mounts

`csn-python-v2-508880e0f611e835631581a2e926aaad95d1008fd8df8fca77b8a7dd273fe904` · [Pinned source](https://github.com/PolyJIT/benchbuild/blob/9ad2ec54d96e97b642b1f06eddcbad9ba7aeaf58/benchbuild/utils/uchroot.py#L128-L145)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def mounts(prefix, __mounts):

Compute the mountpoints of the current user.

Args:
    prefix: Define where the job was running if it ran on a cluster.
    mounts: All mounts the user currently uses in his file system.
Return:
    mntpoints
```

### train · set_custom_boundary

`csn-python-v2-e6431dbba2ca463b9f680d250a72d482c380880c43809fc217aa9fa52b337c20` · [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/parser/spacy_parser.py#L273-L288)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def set_custom_boundary(doc):

Set the sentence boundaries based on the already separated sentences.
:param doc: doc.user_data should have a list of Sentence.
:return doc:
```

### train · get_ranks

`csn-python-v2-21676b40bc922f036714990ab4d0ea20ff66c8e847240565976dbecf7db0e312` · [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/unmerged/rpache/functions_lib.py#L237-L249)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_ranks(values):

Converts raw values into ranks for rank correlation coefficients
:param values: list of values (int/float)
:return: a dict mapping value -> rank
```

### train · condensed_coords

`csn-python-v2-3ce9e18be20f97fba66a8b0f7277c50b935c08eadc14c24fc231b0882f974e5f` · [Pinned source](https://github.com/cggh/scikit-allel/blob/3c979a57a100240ba959dd13f98839349530f215/allel/stats/distance.py#L255-L288)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def condensed_coords(i, j, n):

Transform square distance matrix coordinates to the corresponding
index into a condensed, 1D form of the matrix.

Parameters
----------
i : int
    Row index.
j : int
    Column index.
n : int
    Size of the square matrix (length of first or second dimension).

Returns
-------
ix : int
```

### train · translate_job_state

`csn-python-v2-282bad6a2157f2e036cd532ddb20b96c91bbd92defee4f0b47db5bec2a52df48` · [Pinned source](https://github.com/gbowerman/azurerm/blob/79d40431d3b13f8a36aadbff5029888383d72674/azurerm/amsrp.py#L915-L940)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def translate_job_state(code):

AUX Function to translate the (numeric) state of a Job.

Args:
    nr (int): A valid number to translate.

Returns:
    HTTP response. JSON body.
```

### train · select_icons

`csn-python-v2-f0736d270b56665b31642e895e0f7c4b59ec380d6d571fd87d0fd78d2b9bea37` · [Pinned source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L183-L205)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def select_icons(xmrs, left=None, relation=None, right=None):

Return the list of matching ICONS for *xmrs*.

:class:`~delphin.mrs.components.IndividualConstraint` objects for
*xmrs* match if their `left` matches *left*, `relation` matches
*relation*, and `right` matches *right*. The *left*, *relation*,
and *right* filters are ignored if they are `None`.

Args:
    xmrs (:class:`~delphin.mrs.xmrs.Xmrs`): semantic structure to
        query
    left (str, optional): left variable to match
    relation (str, optional): individual constraint relation to match
    right (str, optional): right variable to match
Returns:
    list: matching ICONS
```

### train · get_sub_dim

`csn-python-v2-a441f4fa7b943a4092be77f221d91d45da222ea2827940a5b3fe57278a4b2a88` · [Pinned source](https://github.com/dshean/pygeotools/blob/5ac745717c0098d01eb293ff1fe32fd7358c76ab/pygeotools/lib/iolib.py#L164-L196)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_sub_dim(src_ds, scale=None, maxdim=1024):

Compute dimensions of subsampled dataset 

Parameters
----------
ds : gdal.Dataset 
    Input GDAL Datset
scale : int, optional
    Scaling factor
maxdim : int, optional 
    Maximum dimension along either axis, in pixels

Returns
-------
ns
    Numper of samples in subsampled output
nl
    Numper of lines in subsampled output
scale 
    Final scaling factor
```

### train · generate_labels

`csn-python-v2-f064151327515280a40a56f78b3a75142adbe6a090bad92943f695392f6ceadf` · [Pinned source](https://github.com/craffel/mir_eval/blob/f41c8dafaea04b411252a516d1965af43c7d531b/mir_eval/util.py#L55-L73)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def generate_labels(items, prefix='__'):

Given an array of items (e.g. events, intervals), create a synthetic label
for each event of the form '(label prefix)(item number)'

Parameters
----------
items : list-like
    A list or array of events or intervals
prefix : str
    This prefix will be prepended to all synthetically generated labels
    (Default value = '__')

Returns
-------
labels : list of str
    Synthetically generated labels
```

### train · generate_key

`csn-python-v2-bd24b09a7ab971f0ef72a544112cac7a0e3ae765967206f063129d0732f90a74` · [Pinned source](https://github.com/learningequality/ricecooker/blob/2f0385282500cb77ef2894646c6f9ce11bd7a853/ricecooker/classes/files.py#L51-L61)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def generate_key(action, path_or_id, settings=None, default=' (default)'):

generate_key: generate key used for caching
Args:
    action (str): how video is being processed (e.g. COMPRESSED or DOWNLOADED)
    path_or_id (str): path to video or youtube_id
    settings (dict): settings for compression or downloading passed in by user
    default (str): if settings are None, default to this extension (avoid overwriting keys)
Returns: filename
```

### train · assert_is_lat

`csn-python-v2-0ad2d9b18565111314e3d720a50e6e5867bd18142b475900b7afd49167f50713` · [Pinned source](https://github.com/csparpa/pyowm/blob/cdd59eb72f32f7238624ceef9b2e2329a5ebd472/pyowm/utils/geo.py#L12-L24)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def assert_is_lat(val):

Checks it the given value is a feasible decimal latitude

:param val: value to be checked
:type val: int of float
:returns:  `None`
:raises: *ValueError* if value is out of latitude boundaries, *AssertionError* if type is wrong
```

### train · f_measure

`csn-python-v2-c00004fe960d5a430fe2209f9b23170b862d564f3abb36fb1d9b5ec1052645c0` · [Pinned source](https://github.com/craffel/mir_eval/blob/f41c8dafaea04b411252a516d1965af43c7d531b/mir_eval/util.py#L211-L234)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def f_measure(precision, recall, beta=1.0):

Compute the f-measure from precision and recall scores.

Parameters
----------
precision : float in (0, 1]
    Precision
recall : float in (0, 1]
    Recall
beta : float > 0
    Weighting factor for f-measure
    (Default value = 1.0)

Returns
-------
f_measure : float
    The weighted f-measure
```

### train · patch_uri

`csn-python-v2-e08aafecbc8758756958bfc0b07d648f8e08d123cb05eda06e35d9553b3ece2e` · [Pinned source](https://github.com/eandersson/amqpstorm/blob/38330906c0af19eea482f43c5ce79bab98a1e064/amqpstorm/compatibility.py#L132-L147)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def patch_uri(uri):

If a custom uri schema is used with python 2.6 (e.g. amqps),
it will ignore some of the parsing logic.

    As a work-around for this we change the amqp/amqps schema
    internally to use http/https.

:param str uri: AMQP Connection string
:rtype: str
```

### train · listdict_to_listlist_and_matrix

`csn-python-v2-c3d50d09b5745d53f6790c7d07ee84d78ab5b66ec8fdbb8a31165b2302a17fe0` · [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L257-L272)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def listdict_to_listlist_and_matrix(sparse):

Transforms the adjacency list representation of a graph
of type listdict into the listlist + weight matrix representation

:param sparse: graph in listdict representation
:returns: couple with listlist representation, and weight matrix
:complexity: linear
```

### train · prettify

`csn-python-v2-decebf6f9f58b889495c4997d518c9db09762216c3a3f7ac9c926144f47366b4` · [Pinned source](https://github.com/SoCo/SoCo/blob/671937e07d7973b78c0cbee153d4f3ad68ec48c6/soco/utils.py#L88-L103)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def prettify(unicode_text):

Return a pretty-printed version of a unicode XML string.

Useful for debugging.

Args:
    unicode_text (str): A text representation of XML (unicode,
        *not* utf-8).

Returns:
    str: A pretty-printed version of the input.
```

### train · parse_route_name_and_version

`csn-python-v2-a72fdb61a88811d8a77389b7f6c6f403a1e9141be9470bdb3144dc22c46f1e49` · [Pinned source](https://github.com/dropbox/stone/blob/2e95cbcd1c48e05cca68c919fd8d24adec6b0f58/stone/frontend/ir_generator.py#L127-L144)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def parse_route_name_and_version(route_repr):

Parse a route representation string and return the route name and version number.

:param route_repr: Route representation string.

:return: A tuple containing route name and version number.
```

### train · build_node

`csn-python-v2-db9e92e230d8369c83891efb1ad97798deaf1b6e79fe0f30b153c3d2701836da` · [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/utils/utils_parser.py#L1-L20)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def build_node(type, name, content):

Wrap up content in to a html node.

:param type: content type (e.g., doc, section, text, figure)
:type path: str
:param name: content name (e.g., the name of the section)
:type path: str
:param name: actual content
:type path: str
:return: new String with content in html format
```

### train · create_container_definition

`csn-python-v2-819461304fa77693a23b9430653c11a7e1d30b8144d13e688dca0f5746e708b2` · [Pinned source](https://github.com/gbowerman/azurerm/blob/79d40431d3b13f8a36aadbff5029888383d72674/azurerm/container.py#L7-L33)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def create_container_definition(container_name, image, port=80, cpu=1.0, memgb=1.5, environment=None):

Makes a python dictionary of container properties.

Args:
    container_name: The name of the container.
    image (str): Container image string. E.g. nginx.
    port (int): TCP port number. E.g. 8080.
    cpu (float): Amount of CPU to allocate to container. E.g. 1.0.
    memgb (float): Memory in GB to allocate to container. E.g. 1.5.
    environment (list): A list of [{'name':'envname', 'value':'envvalue'}].
    Sets environment variables in the container.

Returns:
    A Python dictionary of container properties, pass a list of these to
    create_container_group().
```

### train · in_labelset

`csn-python-v2-695762a4d3b94e073a9f1acc8e029f10b7c25093b35b6df72c883640172d1d38` · [Pinned source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L313-L326)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def in_labelset(xmrs, nodeids, label=None):

Test if all nodeids share a label.

Args:
    nodeids: iterable of nodeids
    label (str, optional): the label that all nodeids must share
Returns:
    bool: `True` if all nodeids share a label, otherwise `False`
```

### train · samtoolsMpileup

`csn-python-v2-108bfd894add7896c5c230a5fd9bf4c7ec200cf9c3e8ccac64031b15815407be` · [Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/bin/compare-consensuses.py#L37-L49)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def samtoolsMpileup(outFile, referenceFile, alignmentFile, executor):

Use samtools mpileup to generate VCF.

@param outFile: The C{str} name to write the output to.
@param referenceFile: The C{str} name of the FASTA file with the reference
    sequence.
@param alignmentFile: The C{str} name of the SAM or BAM alignment file.
@param executor: An C{Executor} instance.
```

### train · summarize

`csn-python-v2-eae5151c43024708d06199ee14e0d2c60f79d452f38bbb3385a1030bee537097` · [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/report.py#L60-L75)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def summarize(logger):

Creates a short summary on the actions that were logged by the given
Logger.

:type  logger: Logger
:param logger: The logger that recorded what happened in the queue.
:rtype:  string
:return: A string summarizing the status of every performed task.
```

### train · tee

`csn-python-v2-766f7011ef80f9192c131960c81171f090993592481039e78e1a078d87ef23bf` · [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/process.py#L26-L66)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def tee(*popenargs, **kwargs):

Run a command as if it were piped though tee.

Output generated by the command is displayed in real time to the terminal.  
It is also captured in strings and returned once the process terminated.  
This function is very useful for logging output from cluster runs.  Naive 
approaches like check_output() are vulnerable to crashes (i.e. if a job 
exceeds its time limit) if they hold all output until the end.  This 
function echos any output as soon as it's generated, so that the cluster 
logging system will still work.
```

### train · status_is

`csn-python-v2-322b4d3a928492457a069804832ce535da5a3eb26f6c826b8f29c43e22d45ed1` · [Pinned source](https://github.com/csparpa/pyowm/blob/cdd59eb72f32f7238624ceef9b2e2329a5ebd472/pyowm/utils/weatherutils.py#L8-L25)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def status_is(weather, status, weather_code_registry):

Checks if the weather status code of a *Weather* object corresponds to the
detailed status indicated. The lookup is performed against the provided 
*WeatherCodeRegistry* object.

:param weather: the *Weather* object whose status code is to be checked
:type weather: *Weather*
:param status: a string indicating a detailed weather status
:type status: str
:param weather_code_registry: a *WeatherCodeRegistry* object
:type weather_code_registry: *WeatherCodeRegistry*
:returns: ``True`` if the check is positive, ``False`` otherwise
```

### train · try_until_succeed

`csn-python-v2-64b930f2c33ebf3d92ab1d4640b78149a37c43dd744d250dbdc7f1b1b69cfbba` · [Pinned source](https://github.com/MacHu-GWU/angora-project/blob/689a60da51cd88680ddbe26e28dbe81e6b01d275/angora/gadget/controlflow.py#L27-L51)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def try_until_succeed(_warning_period, func, *argv, **kwarg):

Try a function until it successfully returns.

Print current exception every ``_warning_period`` times try.

**中文文档**

尝试一个函数直到其成功为止。不适用于会出现死循环的函数。

每隔``_warning_period``次失败, 就会打印当前异常和尝试次数。
```

### train · vcfutilsConsensus

`csn-python-v2-619effc23907b02f5076ba15d7f305dfe3befb71ad1d1d8b0d5bdeff49466b8e` · [Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/bin/compare-consensuses.py#L116-L130)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def vcfutilsConsensus(outFile, vcfFile, id_, _, executor):

Use vcftools to extract consensus FASTA.

@param outFile: The C{str} name to write the output to.
@param vcfFile: The C{str} name of the VCF file with the calls from
    the pileup.
@param id_: The C{str} identifier to use in the resulting FASTA sequence.
@param executor: An C{Executor} instance.
```

### train · has_missing_break

`csn-python-v2-0ca746a900b131469bcd01c974090f7f87f4fa4e9d0a593a88c7c38e57f5f883` · [Pinned source](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/hwrt/segmentation/segmentation.py#L718-L738)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def has_missing_break(real_seg, pred_seg):

Parameters
----------
real_seg : list of integers
    The segmentation as it should be.
pred_seg : list of integers
    The predicted segmentation.

Returns
-------
bool :
    True, if strokes of two different symbols are put in the same symbol.
```

### train · extract_code

`csn-python-v2-424b027b66f905cc67f022f2ab2be55ba4769918df3b5eb53b519ba24817d2c5` · [Pinned source](https://github.com/gbowerman/azurerm/blob/79d40431d3b13f8a36aadbff5029888383d72674/docs/py2md.py#L7-L30)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def extract_code(end_mark, current_str, str_array, line_num):

Extract a multi-line string from a string array, up to a specified end marker.

Args:
    end_mark (str): The end mark string to match for.
    current_str (str): The first line of the string array.
    str_array (list): An array of strings (lines).
    line_num (int): The current offset into the array.

Returns:
    Extended string up to line with end marker.
```

### train · luhn_checksum

`csn-python-v2-1759170033263d9fd3489dc13b39f19f974a6b9d762c71d1712e80d663cafc2d` · [Pinned source](https://github.com/lk-geimfari/mimesis/blob/4b16ee7a8dba6281a904654a88dbb4b052869fc5/mimesis/shortcuts.py#L14-L26)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def luhn_checksum(num: str) -> str:

Calculate a checksum for num using the Luhn algorithm.

:param num: The number to calculate a checksum for as a string.
:return: Checksum for number.
```

### train · get_delimited_string_from_list

`csn-python-v2-cf4aa8af5805bb9af84feb407db15dc68c5cead51ddd7fbbe6dcc247e7539c2b` · [Pinned source](https://github.com/Shapeways/coyote_framework/blob/cb29899b984a21d56bf65d0b1d907073948fe16c/coyote_framework/mixins/stringconversion.py#L17-L37)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_delimited_string_from_list(_list, delimiter=', ', wrap_values_with_char=None, wrap_strings_with_char=None):

Given a list, returns a string representation of that list with specified delimiter and optional string chars

_list -- the list or tuple to stringify
delimiter -- the the character to seperate all values
wrap_values_with_char -- if specified, will wrap all values in list with this character in the representation
wrap_strings_with_char -- if specified, will wrap only values of type str with this character in the representation
```

### train · get_commands_from_commanddict

`csn-python-v2-5e67cdbe559c34b1fbe6d2a8f6f8fb7b16b99ecb4c60f36337140fba45430605` · [Pinned source](https://github.com/SeattleTestbed/seash/blob/40f9d2285662ff8b61e0468b4196acee089b273b/seash_helper.py#L1047-L1078)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_commands_from_commanddict(commanddict):

<Purpose>
  Extracts the commands that are contained in the command dictionary.
  The arguments of these commands are not included.

<Arguments>
  commanddict: A command dictionary in the format specified in
    seash_dictionary.

<Exceptions>
  None

<Side Effects>
  None

<Return>
  A list of commands that are in the commanddict.
```

### train · print_tree_recursive

`csn-python-v2-6abab6a2b58fcb9d5ee65aef7a06d3b0811d7b8008a04057a9ffcb4709d2dd5f` · [Pinned source](https://github.com/djgagne/hagelslag/blob/6fb6c3df90bf4867e13a97d3460b14471d107df1/hagelslag/util/output_tree_ensembles.py#L72-L116)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def print_tree_recursive(tree_obj, node_index, attribute_names=None):

Recursively writes a string representation of a decision tree object.

Parameters
----------
tree_obj : sklearn.tree._tree.Tree object
    A base decision tree object
node_index : int
    Index of the node being printed
attribute_names : list
    List of attribute names

Returns
-------
tree_str : str
    String representation of decision tree in the same format as the parf library.
```

### train · try_ntimes

`csn-python-v2-03d619702fc518deb4e50d4c03136c1cc8fc193b3bd4e878423cfff0df238186` · [Pinned source](https://github.com/MacHu-GWU/angora-project/blob/689a60da51cd88680ddbe26e28dbe81e6b01d275/angora/gadget/controlflow.py#L53-L81)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def try_ntimes(_howmany, func, *argv, **kwarg):

Try a function n times.

Try to execute func(*argv, **kwarg) ``_howmany`` times. If it successfully run 
one time, then return as normal. If it fails N times, then raise the 
exception in the last run.

**中文文档**

反复尝试一个函数或方法``_howmany``次。

对func函数使用try, except, pass 若干次, 期间只要有一次成功, 就正常返回。
如果一次都没有成功, 则行为跟最后一次执行了func(*argv, **kwarg)函数一样。

这个实现利用了python中可以把函数作为一个参数传入另一个函数的特质, 将func
函数中的参数原封不动地封装到了try_ntimes的参数中。只用一个额外参数``_howmany``
控制重复次数。
```

### train · mention_to_tokens

`csn-python-v2-97bfd3aa852a0258a2eb3f44632e5da03c4fbe078c1ef0d882656edfeb9b565c` · [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/learning/disc_models/utils.py#L38-L52)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def mention_to_tokens(mention, token_type='words', lowercase=False):

Extract tokens from the mention

:param mention: mention object.
:param token_type: token type that wants to extract.
:type token_type: str
:param lowercase: use lowercase or not.
:type lowercase: bool
:return: The token list.
:rtype: list
```

### train · pop_kwargs_with_prefix

`csn-python-v2-93333d5119c35e0834b559cd2bcfe96fb3407531a8e6ae8b5ea0e60a02370d47` · [Pinned source](https://github.com/janpipek/physt/blob/6dd441b073514e7728235f50b2352d56aacf38d4/physt/plotting/common.py#L73-L87)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def pop_kwargs_with_prefix(prefix: str, kwargs: dict) -> dict:

Pop all items from a dictionary that have keys beginning with a prefix.

Parameters
----------
prefix : str
kwargs : dict

Returns
-------
kwargs : dict
    Items popped from the original directory, with prefix removed.
```

### train · palindrome

`csn-python-v2-d641c8c56c7b6e42854abdc08dd301670e6392e21f8ff42afbb214bc06b09ee2` · [Pinned source](https://github.com/klavinslab/coral/blob/17f59591211562a59a051f474cd6cecba4829df9/coral/sequence/_sequence.py#L444-L465)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def palindrome(seq):

Test whether a sequence is palindrome.

:param seq: Sequence to analyze (DNA or RNA).
:type seq: coral.DNA or coral.RNA
:returns: Whether a sequence is a palindrome.
:rtype: bool
```

### train · pow4

`csn-python-v2-99d9b079963f71082138a5f90028c345d66f8fba9c36dea3f50903bf30758929` · [Pinned source](https://github.com/Microsoft/nni/blob/c7cc8db32da8d2ec77a382a55089f4e17247ce41/src/sdk/pynni/nni/curvefitting_assessor/curvefunctions.py#L152-L168)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def pow4(x, alpha, a, b, c):

pow4

Parameters
----------
x: int
alpha: float
a: float
b: float
c: float

Returns
-------
float
    c - (a*x+b)**-alpha
```

### train · toStringDuration

`csn-python-v2-b0e4d67c53840c468b6dfcb884314415f00d6ad8c50b46c667dec0621081a749` · [Pinned source](https://github.com/NASA-AMMOS/AIT-Core/blob/9d85bd9c738e7a6a6fbdff672bea708238b02a3a/ait/core/util.py#L378-L396)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def toStringDuration(duration):

Returns a description of the given duration in the most appropriate
units (e.g. seconds, ms, us, or ns).
```

### train · dr_hill_zero_background

`csn-python-v2-adad343e375b44c4c23b5d8eec33c0bec85d1da216a398de548fca819c7b7a8e` · [Pinned source](https://github.com/Microsoft/nni/blob/c7cc8db32da8d2ec77a382a55089f4e17247ce41/src/sdk/pynni/nni/curvefitting_assessor/curvefunctions.py#L110-L125)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def dr_hill_zero_background(x, theta, eta, kappa):

dr hill zero background

Parameters
----------
x: int
theta: float
eta: float
kappa: float

Returns
-------
float
    (theta* x**eta) / (kappa**eta + x**eta)
```

### validation · enumeration

`csn-python-v2-a8ff9b082ca8d178b4de5e9f358fb9db51d5f7a84d081cc6ea98dbd03a78b68b` · [Pinned source](https://github.com/alimanfoo/csvvalidator/blob/50a86eefdc549c48f65a91a5c0a66099010ee65d/csvvalidator.py#L917-L940)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def enumeration(*args):

Return a value check function which raises a value error if the value is not
in a pre-defined enumeration of values.

If you pass in a list, tuple or set as the single argument, it is assumed
that the list/tuple/set defines the membership of the enumeration.

If you pass in more than on argument, it is assumed the arguments themselves
define the enumeration.
```

### validation · number_range_exclusive

`csn-python-v2-6fd08f6f4d6b98f4b749c9e08ac5e6deaa3d41142e3fd0bd413128c660addb7c` · [Pinned source](https://github.com/alimanfoo/csvvalidator/blob/50a86eefdc549c48f65a91a5c0a66099010ee65d/csvvalidator.py#L987-L998)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def number_range_exclusive(min, max, type=float):

Return a value check function which raises a ValueError if the supplied
value when cast as `type` is less than or equal to `min` or greater than
or equal to `max`.
```

### validation · get_text_fingerprint

`csn-python-v2-cf1e1b7ee50dddd6cfa246c0d61d9a4cc6a5bd0bec27ef58c55c704abadee6d7` · [Pinned source](https://github.com/MacHu-GWU/pathlib_mate-project/blob/f9fb99dd7cc9ea05d1bec8b9ce8f659e8d97b0f1/pathlib_mate/hashes.py#L8-L15)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def get_text_fingerprint(text, hash_meth, encoding='utf-8'):

Use default hash method to return hash value of a piece of string
default setting use 'utf-8' encoding.
```

### validation · fnmatches

`csn-python-v2-16e9bbd549d92709b4564e73b409afb825f98db3573cc363a70b771a571c8e84` · [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/io/fileutil.py#L192-L204)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def fnmatches(fname, patterns, matchfun):

"
matches?
:param fname: file name
:type fname: str
:param patterns: list of filename pattern. see fnmatch.fnamtch
:type patterns: [str]
:rtype: generator of bool
```

### validation · use

`csn-python-v2-15f44888de89d758385ae43a00daa2334949e2aaf491e002f15da63fe9ef9a10` · [Pinned source](https://github.com/armet/python-armet/blob/d61eca9082256cb1e7f7f3c7f2fbc4b697157de7/armet/helpers.py#L5-L18)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def use(**kwargs):

Updates the active resource configuration to the passed
keyword arguments.

Invoking this method without passing arguments will just return the
active resource configuration.

@returns
    The previous configuration.
```

### validation · merge_results

`csn-python-v2-9c0ece87f2174c02a23a7133a3acc1dcd7a3764ce046731d29c244c8779c5a04` · [Pinned source](https://github.com/VingtCinq/python-mailchimp/blob/1b472f1b64fdde974732ac4b7ed48908bb707260/mailchimp3/helpers.py#L103-L125)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def merge_results(x, y):

Given two dicts, x and y, merge them into a new dict as a shallow copy.

The result only differs from `x.update(y)` in the way that it handles list
values when both x and y have list values for the same key. In which case
the returned dictionary, z, has a value according to:
  z[key] = x[key] + z[key]

:param x: The first dictionary
:type x: :py:class:`dict`
:param y: The second dictionary
:type y: :py:class:`dict`
:returns: The merged dictionary
:rtype: :py:class:`dict`
```

### validation · unpack_args

`csn-python-v2-7af6e65393d96628b42cc723f0a51b89cd0e45fcce54ec5a6b6b8ca00b5e3ebe` · [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/basic.py#L109-L128)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def unpack_args(classfun, nth=0):

args 갯수가 nth + 1 개 일때, 그게 만약 tuple이면, unpack
:param classfun:
:param nth: nth = 0, 일반 함수, nth = 1: 클래스 함수 1이 self니깐.
:return:
```

### validation · pairwise

`csn-python-v2-19a27ea1ef5b1f3ece215a39444563a546a52cda1fa911852309386b2ab8a559` · [Pinned source](https://github.com/lesscpy/lesscpy/blob/51e392fb4a3cd4ccfb6175e0e42ce7d2f6b78126/lesscpy/lessc/utility.py#L37-L50)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def pairwise(lst):

yield item i and item i+1 in lst. e.g.
    (lst[0], lst[1]), (lst[1], lst[2]), ..., (lst[-1], None)
Args:
    lst (list): List to process
Returns:
    list
```

### validation · update

`csn-python-v2-de590f6111f095a740b4c899f02848b779fc2f4941c3b0a1af52f5df7d5ba35c` · [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/database.py#L199-L227)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def update(cursor, table, where_kv, commit=True, **field_values):

db update 쿼리 빌딩 및 실행, 단, commit은
:param cursor: 커서
:type cursor: Cursor
:param table: 테이블 이름
:type table: str
:param where_kv: 업데이트 where 조건 dictionary, key:field, value:equal condition only
:type where_kv: dict
:param field_values: kwarg 업데이트용
:type field_values: dict
:param commit: 커밋 여부
:type commit: bool
:return:
```

### validation · insert_or_update

`csn-python-v2-30013402c491f7b756553feb63163e98d1d3a94a47d5fca502d0fdab78355911` · [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/database.py#L231-L258)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def insert_or_update(cursor, table, commit=True, **field_values):

db update 쿼리 빌딩 및 실행, 단, commit은
:param cursor: 커서
:type cursor: Cursor
:param table: 테이블이름
:type table: str
:param commit: 커밋 여부
:type commit: bool
:param field_values: insert 또는 업데이트 할 필드 및 값 dict pairs
:type field_values:dict
:return:
```

### validation · parse_amc

`csn-python-v2-d51fdf35fd14a6658f28c72898f7cd5b82432215460368aeff2fb9308c79eef0` · [Pinned source](https://github.com/EmbodiedCognition/pagoda/blob/8892f847026d98aba8646ecbc4589397e6dec7bd/pagoda/parser.py#L486-L523)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def parse_amc(source):

Parse an AMC motion capture data file.

Parameters
----------
source : file
    A file-like object that contains AMC motion capture text.

Yields
------
frame : dict
    Yields a series of motion capture frames. Each frame is a dictionary
    that maps a bone name to a list of the DOF configurations for that bone.
```

### validation · parse

`csn-python-v2-3f1d7dfb025ded4807b1a796328c1aefb9a915a4d2cb17fa2e17cc2f262d0acf` · [Pinned source](https://github.com/armet/python-armet/blob/d61eca9082256cb1e7f7f3c7f2fbc4b697157de7/armet/pagination.py#L12-L56)
License: PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW. Repository tree: read.
Issues: No automated issues. Review file coverage and semantic separation.

```text
Implement this Python function. Return only Python code.

def parse(specifiers):

Consumes set specifiers as text and forms a generator to retrieve
the requested ranges.

@param[in] specifiers
    Expected syntax is from the byte-range-specifier ABNF found in the
    [RFC 2616]; eg. 15-17,151,-16,26-278,15

@returns
    Consecutive tuples that describe the requested range; eg. (1, 72) or
    (1, 1) [read as 1 to 72 or 1 to 1].
```

## Same-split reserves

- train: `csn-python-v2-e9b80994f2cc3fa8768ba96f95ba699153e1b062d7a030b7018ef3a9b5ac748f` [prune_empty_node](https://github.com/coldfix/udiskie/blob/804c9d27df6f7361fec3097c432398f2d702f911/udiskie/mount.py#L844-L862) · ACCEPT_CANDIDATE · PENDING

```text
Implement this Python function. Return only Python code.

def prune_empty_node(node, seen):

Recursively remove empty branches and return whether this makes the node
itself empty.

The ``seen`` parameter is used to avoid infinite recursion due to cycles
(you never know).
```

- validation: `csn-python-v2-79c390f81dfe3b410bd3e2f605b862b82a7c91c3cd87bb4769bde46428dd558d` [get_residuals_update_tile](https://github.com/peri-source/peri/blob/61beed5deaaf978ab31ed716e8470d86ba639867/peri/opt/optimize.py#L400-L421) · HOLD · Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded

```text
Implement this Python function. Return only Python code.

def get_residuals_update_tile(st, padded_tile):

Translates a tile in the padded image to the unpadded image.

Given a state and a tile that corresponds to the padded image, returns
a tile that corresponds to the the corresponding pixels of the difference
image

Parameters
----------
    st : :class:`peri.states.State`
        The state
    padded_tile : :class:`peri.util.Tile`
        The tile in the padded image.

Returns
-------
    :class:`peri.util.Tile`
        The tile corresponding to padded_tile in the unpadded image.
```

