# Final dataset review preparation

The [prompt recommendations](final-prompt-recommendations.csv) cover all 240 proposals and 140 reserves. Each row preserves the full prompt, source URL, archived commit, recommendation and reason. ACCEPT_CANDIDATE means a prompt is suitable for provisional selection and still needs sign-off.

| Split | Original accepts retained | Original rejected | Original needs review | Reserves promoted | Provisional total | Shortfall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 61 | 83 | 56 | 27 | 88 | 112 |
| validation | 6 | 21 | 13 | 10 | 16 | 24 |

## Prompt decisions

The review considered the signature and docstring, standalone implementation, external libraries or project objects, and whether the output is defined. Typical exclusions include example-only docstrings, undocumented project schemas, and prompts tied to a device API. Ambiguous contracts remain outside the provisional set.

All rows were rescreened against the 20 frozen MBPP+ tasks by ID, normalized name, lexical similarity and task-specific concept rules. The review also excluded list flattening variants related to Mbpp/65 and duplicate-handling variants related to Mbpp/19. Each promoted reserve was checked against the selected prompts across both partitions for duplicate IDs, names, archived solution ASTs and near-duplicate descriptions. Differently worded equivalents still require human review against the benchmark behavior. The CSV records both task IDs for each same-partition replacement.

## Provisional prompts and replacements

### Train

| Candidate source | Repository | Replaces rejected function |
| --- | --- | --- |
| [area](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/polygon.py#L12-L23) | jilljenn/tryalgo | Retained original |
| [write](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/file.py#L118-L135) | knipknap/exscript | Retained original |
| [separate_ctrlpts_weights](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L217-L235) | orbingol/NURBS-Python | Retained original |
| [lss](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L1656-L1666) | bxlab/bx-python | Retained original |
| [normalizeBoolean](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/Lib/fontParts/base/normalizers.py#L721-L733) | robotools/fontParts | Retained original |
| [dfs_iterative](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L25-L41) | jilljenn/tryalgo | Retained original |
| [part_sum](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum_divide.py#L8-L21) | jilljenn/tryalgo | Retained original |
| [rectangles_from_histogram](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/rectangles_from_histogram.py#L8-L28) | jilljenn/tryalgo | Retained original |
| [min_scalar_prod](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/scalar.py#L8-L18) | jilljenn/tryalgo | Retained original |
| [parse_prefix](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/ipv6.py#L136-L154) | knipknap/exscript | Retained original |
| [vector_cross](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L20-L59) | orbingol/NURBS-Python | Retained original |
| [knapsack2](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/knapsack.py#L45-L83) | jilljenn/tryalgo | Retained original |
| [anagrams](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/anagrams.py#L9-L32) | jilljenn/tryalgo | Retained original |
| [cut_nodes_edges](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/biconnected_components.py#L10-L62) | jilljenn/tryalgo | Retained original |
| [next_permutation](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/next_permutation.py#L11-L36) | jilljenn/tryalgo | Retained original |
| [intervals_union](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/intervals_union.py#L8-L29) | jilljenn/tryalgo | Retained original |
| [lharmonicmean](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L285-L295) | bxlab/bx-python | Retained original |
| [split_lines](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py#L62-L107) | wandb/client | Retained original |
| [point_translate](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L281-L303) | orbingol/NURBS-Python | Retained original |
| [this_and_prev](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/graph/graph.py#L89-L99) | bcbio/bcbio-nextgen | Retained original |
| [longest_common_subsequence](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/longest_common_subsequence.py#L8-L40) | jilljenn/tryalgo | Retained original |
| [pl](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/pstat.py#L543-L555) | bxlab/bx-python | Retained original |
| [dfs_grid](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L86-L106) | jilljenn/tryalgo | Retained original |
| [reduce_multiline](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L166-L177) | KnowledgeLinks/rdfframework | Retained original |
| [permutation_rank](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/permutation_rank.py#L7-L26) | jilljenn/tryalgo | Retained original |
| [ltrimboth](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L708-L721) | bxlab/bx-python | Retained original |
| [tarjan](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L55-L104) | jilljenn/tryalgo | Retained original |
| [binom](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L43-L52) | jilljenn/tryalgo | Retained original |
| [filter_list_by_indices](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L646-L657) | SBRG/ssbio | Retained original |
| [fast_exponentiation2](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/fast_exponentiation.py#L7-L26) | jilljenn/tryalgo | Retained original |
| [find_multiplicity](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/helpers.py#L115-L137) | orbingol/NURBS-Python | Retained original |
| [maximum_border_length](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/knuth_morris_pratt.py#L10-L26) | jilljenn/tryalgo | Retained original |
| [matrix_mult_opt_order](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/matrix_chain_mult.py#L9-L32) | jilljenn/tryalgo | Retained original |
| [read](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/horn_sat.py#L24-L52) | jilljenn/tryalgo | Retained original |
| [find_cycle](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L110-L136) | jilljenn/tryalgo | Retained original |
| [relative_abundance](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L67-L92) | christophertbrown/bioscripts | Retained original |
| [backward_substitution](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L487-L506) | orbingol/NURBS-Python | Retained original |
| [split_list_by_n](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L723-L735) | SBRG/ssbio | Retained original |
| [eulerian_tour_directed](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/eulerian_tour.py#L41-L63) | jilljenn/tryalgo | Retained original |
| [format_max_width](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L224-L298) | KnowledgeLinks/rdfframework | Retained original |
| [doolittle](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/_linalg.py#L14-L42) | orbingol/NURBS-Python | Retained original |
| [vector_is_zero](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L261-L278) | orbingol/NURBS-Python | Retained original |
| [matrix_to_listlist](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L223-L238) | jilljenn/tryalgo | Retained original |
| [extract](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/huffman.py#L29-L46) | jilljenn/tryalgo | Retained original |
| [normalize](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/knotvector.py#L69-L95) | orbingol/NURBS-Python | Retained original |
| [matrix_transpose](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L342-L360) | orbingol/NURBS-Python | Retained original |
| [matrix_multiply](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L363-L380) | orbingol/NURBS-Python | Retained original |
| [downsample](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/util.py#L637-L652) | wandb/client | Retained original |
| [conv_to_float](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L854-L874) | SBRG/ssbio | Retained original |
| [normalize_ip](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/ipv4.py#L72-L86) | knipknap/exscript | Retained original |
| [vector_sum](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L106-L122) | orbingol/NURBS-Python | Retained original |
| [parse_cigar](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_variation.py#L83-L91) | christophertbrown/bioscripts | Retained original |
| [lsumdiffsquared](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L1685-L1696) | bxlab/bx-python | Retained original |
| [combine_ctrlpts_weights](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L190-L214) | orbingol/NURBS-Python | Retained original |
| [is_autosomal](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/heterogeneity/chromhacks.py#L11-L22) | bcbio/bcbio-nextgen | Retained original |
| [bits_clear_in_range](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/intervals/operations/__init__.py#L31-L40) | bxlab/bx-python | Retained original |
| [lF_value](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L1557-L1567) | bxlab/bx-python | Retained original |
| [lmean](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L298-L308) | bxlab/bx-python | Retained original |
| [double_check_attribute](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L199-L219) | SBRG/ssbio | Retained original |
| [make_triple](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/baseutilities.py#L277-L288) | KnowledgeLinks/rdfframework | Retained original |
| [complete_features](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/rnaseq/gtf.py#L89-L98) | bcbio/bcbio-nextgen | Retained original |
| [subset_sum](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum.py#L8-L21) | jilljenn/tryalgo | is_cwl_record |
| [bezout](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L19-L29) | jilljenn/tryalgo | to_single_data |
| [eratosthene](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/primes.py#L9-L24) | jilljenn/tryalgo | filter_paired |
| [manacher](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/manacher.py#L24-L51) | jilljenn/tryalgo | tyn_calus_scaling |
| [max_interval_intersec](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/max_interval_intersec.py#L8-L23) | jilljenn/tryalgo | handle_combined_input |
| [dictdict_to_listdict](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L275-L294) | jilljenn/tryalgo | standard |
| [make_flow_labels](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L320-L336) | jilljenn/tryalgo | models_to_table |
| [extract_path](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L300-L314) | jilljenn/tryalgo | set_signature |
| [write_graph](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L73-L133) | jilljenn/tryalgo | estimate |
| [bellman_ford](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/bellman_ford.py#L8-L35) | jilljenn/tryalgo | sample_alt_and_depth |
| [kuhn_munkres](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/kuhn_munkres.py#L42-L104) | jilljenn/tryalgo | out_8 |
| [sanitize_dict](https://github.com/PMEAL/OpenPNM/blob/0547b5724ffedc0a593aae48639d36fe10e0baed/openpnm/utils/misc.py#L267-L280) | PMEAL/OpenPNM | jenkins_rao |
| [replace](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/string.py#L27-L41) | knipknap/exscript | unpack_worlds |
| [nested_shape](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/wandb_torch.py#L20-L42) | wandb/client | print_featurelist |
| [flip_ctrlpts2d](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L61-L83) | orbingol/NURBS-Python | bcftoolsMpileup |
| [strip_end](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/hwrt/datasets/mfrdb.py#L91-L95) | MartinThoma/hwrt | get_components_for_species |
| [ternary_search](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/binary_search.py#L108-L125) | jilljenn/tryalgo | parse_s2bins |
| [rectangles_from_points](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/rectangles_from_points.py#L8-L29) | jilljenn/tryalgo | findCodons |
| [to_multiregion](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/pipeline/shared.py#L261-L272) | bcbio/bcbio-nextgen | map_trigger |
| [levenshtein](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/levenshtein.py#L8-L25) | jilljenn/tryalgo | genome_info |
| [bitScoreToEValue](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/dark/blast/score.py#L24-L42) | acorg/dark-matter | discard_events |
| [reverse](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L131-L137) | jilljenn/tryalgo | cuboid |
| [readline](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/align/maf.py#L203-L210) | bxlab/bx-python | execline |
| [force_string](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L660-L678) | SBRG/ssbio | compute_knot_vector |
| [absolute_abundance](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L45-L65) | christophertbrown/bioscripts | end_of_history |
| [calc_custom](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L13-L27) | christophertbrown/bioscripts | strand_unknown |
| [windows_k_distinct](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/windows_k_distinct.py#L8-L30) | jilljenn/tryalgo | flat_list |

### Validation

| Candidate source | Repository | Replaces rejected function |
| --- | --- | --- |
| [str_time_to_day_seconds](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L204-L212) | CxAalto/gtfspy | Retained original |
| [unflatten](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/flatten.py#L51-L85) | ManiacalLabs/BiblioPixel | Retained original |
| [inversion_psf_shape_tag_from_inversion_psf_shape](https://github.com/Jammy2211/PyAutoLens/blob/91e50369c7a9c048c83d217625578b72423cd5a7/autolens/pipeline/tagging.py#L73-L88) | Jammy2211/PyAutoLens | Retained original |
| [flatten](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/flatten.py#L1-L48) | ManiacalLabs/BiblioPixel | Retained original |
| [parse_defines](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/acts.py#L229-L244) | tonyfischetti/sake | Retained original |
| [list_move_to_front](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/swhlab/common.py#L125-L131) | swharden/SWHLab | Retained original |
| [queen_constraint](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/csp.py#L392-L395) | hobson/aima | barv |
| [to_triplets](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/colors/make.py#L76-L94) | ManiacalLabs/BiblioPixel | index_lastnot |
| [forwardSlash](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L625-L629) | swharden/SWHLab | array_map2 |
| [class_name](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/class_name.py#L1-L9) | ManiacalLabs/BiblioPixel | wfs2mat |
| [fill](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/layout/geometry/strip.py#L22-L30) | ManiacalLabs/BiblioPixel | infer_missing_backwards_edge |
| [execute](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L176-L189) | CxAalto/gtfspy | for_each |
| [histogram](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L432-L443) | hobson/aima | find_seqs |
| [memoize](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L606-L624) | hobson/aima | mapvo |
| [groupsFromKey](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L562-L586) | swharden/SWHLab | delitem_via_pathlist |
| [get_sinks](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/build.py#L344-L355) | tonyfischetti/sake | ordered_plane_redshifts_from_galaxies |

## Archived license evidence

The archived license records matched the audit hashes. The root license files retrieved at the archived commits matched the archive bytes for 22 repositories. The pinned pybel-tools root file states Apache 2.0 and differs from the archive's MIT-like text. Its prompts are excluded under the current MIT-only rule.

| Repository | Commit-pinned root license | Evidence | Decision still required |
| --- | --- | --- | --- |
| jilljenn/tryalgo | [89a4dd9655e7 LICENSE](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| orbingol/NURBS-Python | [b1c6a8b51cf1 LICENSE](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| bxlab/bx-python | [09cb72528480 LICENSE](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| knipknap/exscript | [72718eee3e87 COPYING](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/COPYING) | Byte-for-byte match | File and docstring coverage pending |
| bcbio/bcbio-nextgen | [6a9348c0054c LICENSE.txt](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/LICENSE.txt) | Byte-for-byte match | File and docstring coverage pending |
| wandb/client | [7d08954ed567 LICENSE](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| PMEAL/OpenPNM | [0547b5724ffe LICENSE](https://github.com/PMEAL/OpenPNM/blob/0547b5724ffedc0a593aae48639d36fe10e0baed/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| acorg/dark-matter | [c78a1bf26266 LICENSE](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| pyvisa/pyvisa | [b8b2d4371e1f LICENSE](https://github.com/pyvisa/pyvisa/blob/b8b2d4371e1f00782856aa9176ff1ced6bcb3798/LICENSE) | Byte-for-byte match | No provisionally selected rows |
| KnowledgeLinks/rdfframework | [9ec32dcc4bed LICENSE.md](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/LICENSE.md) | Byte-for-byte match | File and docstring coverage pending |
| MartinThoma/hwrt | [725c21a3d0f5 LICENSE](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| SBRG/ssbio | [e9449e64ffc1 LICENSE](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| robotools/fontParts | [d2ff106fe95f LICENSE](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| christophertbrown/bioscripts | [83b2566b3a57 LICENSE](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| ihgazni2/elist | [8c07b5029bda LICENSE](https://github.com/ihgazni2/elist/blob/8c07b5029bda34ead60ce10335ceb145f209263c/LICENSE) | Byte-for-byte match | No provisionally selected rows |
| hobson/aima | [3572b2fb9203 LICENSE.txt](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/LICENSE.txt) | Byte-for-byte match | File and docstring coverage pending |
| swharden/SWHLab | [a86c3c65323c LICENSE](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| CxAalto/gtfspy | [bddba4b74faa LICENSE.txt](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/LICENSE.txt) | Byte-for-byte match | File and docstring coverage pending |
| Jammy2211/PyAutoLens | [91e50369c7a9 LICENSE](https://github.com/Jammy2211/PyAutoLens/blob/91e50369c7a9c048c83d217625578b72423cd5a7/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| ManiacalLabs/BiblioPixel | [fd97e6c651a4 LICENSE](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| tonyfischetti/sake | [b7ad20fe8e71 LICENSE](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/LICENSE) | Byte-for-byte match | File and docstring coverage pending |
| pybel/pybel-tools | [3491adea0ac4 LICENSE](https://github.com/pybel/pybel-tools/blob/3491adea0ac4ee60f57275ef72f9b73da6dbfe0c/LICENSE) | Apache-2.0 at pinned commit; differs from archived MIT-like text | Excluded for this MIT-only selection |
| GaryLee/cmdlet | [5852a63fc2c7 LICENSE.txt](https://github.com/GaryLee/cmdlet/blob/5852a63fc2c7dd723a3d7abe18455f8dacb49433/LICENSE.txt) | Byte-for-byte match | No provisionally selected rows |

A root-file match verifies the archived evidence. The reviewer still needs to check each selected file and docstring for coverage, file headers, nested and vendored terms, and copyright and notice retention. No repository or dataset approval was issued.

## Before teacher generation

1. Resolve promising ambiguous prompts or add candidates from the same upstream partitions to fill the shortfall. Repeat the quality, split duplicate and frozen-pilot checks.
2. Approve the exact prompt IDs, bytes and split assignments, source-file license evidence and semantic overlap decisions. Freeze that selection before manifest export. The existing repo-level selector can choose different rows, so the authorized export must preserve the specific signed-off IDs and text.
3. For the shortest path to a smoke job, seek separate approval for a reviewed subset of about eight train and four validation prompts. Confirm the pinned local teacher checkpoint and compatible Python, PyTorch and CUDA runtime on Turing. Obtain Slurm budget and job authorization and supply the approved manifest and project approval setting. The full teacher run also requires the completed 200/40 selection.
4. After an authorized smoke run, check the run provenance, stopping and usable completion counts before requesting full teacher generation and student training.
