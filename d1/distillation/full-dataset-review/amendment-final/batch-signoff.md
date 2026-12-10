# Pending 200/40 batch sign-off

Supplemental Qwen experiment. Every human decision remains PENDING.

Draft SHA-256 `f34d5bad268c44b51d6113e9b0236fa4040ae014c95096053b264e9f36da253c`

| Split | Ready for human sign-off | Held | Approved |
| --- | ---: | ---: | ---: |
| train | 191 | 9 | 0 |
| validation | 39 | 1 | 0 |

Review the same-split swap before signing batch decisions. Verify source license scope, prompt quality, and semantic separation from the frozen pilot. Screens are heuristic.

See [row evidence](row-evidence.json) for source hashes, root notices, the original and revised prompt hashes, and pilot matches. See [notice checks](notice-checks.json) for pinned retrieval attempts and additional notice details. Publisher archives do not independently prove coverage of hidden or export-excluded paths.

The draft status prevents export through the existing approval gate. After review, create a new checked REVIEW_ONLY packet and obtain explicit approvals bound to that packet's bytes.

## Same-split swap

- Exclude `csn-python-v2-d499cbfc2815cdb45ccf91fd134c0f453840581f551112f584efd3d7a61fc3e4` (pl, confirmed GPLv2). Review `csn-python-v2-e9b80994f2cc3fa8768ba96f95ba699153e1b062d7a030b7018ef3a9b5ac748f` (prune_empty_node).
- The replacement's source SHA-256 is `49abc97ed2a29459161f3bdcc191a9268859f63dca7216bdc2c464907334b084`. The prior pinned Git tree found no additional applicable notice candidates. The source header raised no competing license flag. Preserve the copyright and full MIT notice for covered material.
- [Pinned root notice](https://github.com/coldfix/udiskie/blob/804c9d27df6f7361fec3097c432398f2d702f911/COPYING) SHA-256 `479d88114f425f69482003603c26875156fd38c7e50ff86e885623572a36e077`. Matches archived evidence: True.

## Resolve held groups first

### Confirm narrower contract against source before approval

- train is_autosomal `csn-python-v2-3b77fb1ac229827acfd40b24055231d20877c4d8ae0ec9d40a0bd41c28b46950` Confirm narrower contract against source before approval [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/heterogeneity/chromhacks.py#L11-L22)
- train write_graph `csn-python-v2-f0696c06b16abe45dcaa97720567d8f43a7c79d88816dd3ea1ce4ed8013a50eb` Confirm narrower contract against source before approval [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L73-L133)
- validation execute `csn-python-v2-04f902cfbf377c2a8f2a02a5eaa2610b5915980caea8b2bbd5e34131eee14322` Confirm narrower contract against source before approval [Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L176-L189)
- train get_volumes_from `csn-python-v2-32995f1874437f4562518e144c67af8bad26597138e6a2d4988936fdeb13e830` Confirm narrower contract against source before approval [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/runner/utils.py#L112-L167)

### https://github.com/wandb/client/tree/7d08954ed5674fee223cd85ed0d8518fe47266b2

- train split_lines `csn-python-v2-491cda15bb896d9348eb84bdb8f106202fbc21193bedb4817bddea91c436e0b9` Vendored source path needs separate license evidence | Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive" [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py#L62-L107)
- train downsample `csn-python-v2-e617ae688cb8d990b43e8ecdf6266dbef33f172d29dc3ec1758844bfc7f85c06` Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive" [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/util.py#L637-L652)
- train nested_shape `csn-python-v2-c622dc94a8a2ae90a557d10bcdd7e63e167000debaf65a77819cf268f3e5ddbe` Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive" [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/wandb_torch.py#L20-L42)

### Check applicability of pinned additional notice: https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/THIRD_PARTY_NOTICES.txt

- train explode_azure_storage_url `csn-python-v2-bd2e4d451cdec331fb70ef6ead1697a8cc8165aa0cf03571fa917815fb6adf9b` Check applicability of pinned additional notice: https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/THIRD_PARTY_NOTICES.txt [Pinned source](https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/blobxfer/util.py#L367-L385)

### Pilot flags for amended prompt: [["Mbpp/62", "possible_pilot_semantic_overlap"]]

- train max_interval_intersec `csn-python-v2-7f15172c58a45e40399fac5f06aa59c5572170118913c8a8cc23b1f17de9b8e7` Pilot flags for amended prompt: [["Mbpp/62", "possible_pilot_semantic_overlap"]] [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/max_interval_intersec.py#L8-L23)
  Recommend distinct. It sweeps half-open intervals and returns overlap depth and a maximizing coordinate. Mbpp/62 returns the smallest element of a list. Human overlap decision remains PENDING.

### Pilot flags for amended prompt: [["Mbpp/66", "possible_pilot_semantic_overlap"]]

- train absolute_abundance `csn-python-v2-52bb47b5c3ff5980fdc79d886a834fa94da9e12dac2d11232f3e522512a47b07` Pilot flags for amended prompt: [["Mbpp/66", "possible_pilot_semantic_overlap"]] [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L45-L65)
  Recommend distinct. It computes per-sample normalized percentages and their unassembled remainder. Mbpp/66 counts positive elements in a list. Human overlap decision remains PENDING.

### Vendored source path needs separate license evidence

- train split_lines `csn-python-v2-491cda15bb896d9348eb84bdb8f106202fbc21193bedb4817bddea91c436e0b9` Vendored source path needs separate license evidence | Nested and vendored notice inventory unresolved: HTTP Error 403: rate limit exceeded; publisher archive: "There is no item named 'client-7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py' in the archive" [Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/vendor/prompt_toolkit/layout/utils.py#L62-L107)

## train sign-off batch 1

Scope SHA-256 `7642d6f029c0363dc8af74899e34823a5f1cf65679fabd6d961cd860b58d7845`

- area `csn-python-v2-bb7fbc2c7188fc1b352483ba89188360bdec2c8ca142c0834b21eb60eabdef5e` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/polygon.py#L12-L23)
- write `csn-python-v2-dce82995fd9b6007d97b03a38c85ca22205cf68e137c563c2ab5961da354441d` [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/file.py#L118-L135)
- separate_ctrlpts_weights `csn-python-v2-1ae39b3d4b95360ee046a1a1f4a788e9285663fad9f8125ede6145279df738ae` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L217-L235)
- normalizeBoolean `csn-python-v2-522670753960b00af6794149205772c17534c13df8dd2aef60d7548c313a056b` [Pinned source](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/Lib/fontParts/base/normalizers.py#L721-L733)
- dfs_iterative `csn-python-v2-6b82d4a40542d527c896b4c2037ccd0a77ada703eec131e90d30a3dbb45483b5` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L25-L41)
- part_sum `csn-python-v2-efc1db1248756b52b164aa8cf0ec15d4f56efa5e88c3acb642e393de426e72f2` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum_divide.py#L8-L21)
- rectangles_from_histogram `csn-python-v2-fbd649aec782f3dd8f365f3414f663d8e49a09b225aa99e291b9e5766f66febc` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/rectangles_from_histogram.py#L8-L28)
- min_scalar_prod `csn-python-v2-492cdb186d1f12e1cb9c889a49a8a68bab221e8fd56e1ff48eeb52144a35efba` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/scalar.py#L8-L18)
- parse_prefix `csn-python-v2-28f417a0ff092f6a4a58b94034d722e004f76ad510f7d92c692adfb08404e11b` [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/ipv6.py#L136-L154)
- vector_cross `csn-python-v2-9affbc36820c8aed6d308021dfde82f6184ab820dc503d6a28b04f7a1a67dff4` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L20-L59)
- knapsack2 `csn-python-v2-bcb120eca1462e55cec7df9e86e92473b4fcd585d53ab173cdbffa815f10f208` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/knapsack.py#L45-L83)
- anagrams `csn-python-v2-cd4353f2cbd464b4eb69f9f21d9bf9d2539e53362300ce511fe92f510bb0457b` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/anagrams.py#L9-L32)
- cut_nodes_edges `csn-python-v2-9f58be1b7602171660b5dc23014e46e20ad91945105a7af3c1e38b15b4b8898f` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/biconnected_components.py#L10-L62)
- next_permutation `csn-python-v2-d9843d9e4bb05b20e4bc0eecfb9883dad35c215c272c5eccb6fe17bb85a1500a` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/next_permutation.py#L11-L36)
- intervals_union `csn-python-v2-8f16a4fcc5623dabb3327a52af0d83c54ddce8d4c5467b9ce18638a951577dba` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/intervals_union.py#L8-L29)
- point_translate `csn-python-v2-c43b3afc5cd9b99fbb80ec3b38885d87e3af1b4a2bd04a4006f15bfd71817f82` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L281-L303)
- this_and_prev `csn-python-v2-7c0146946c032336107b52fd230477f78516e35302299d2745d54b6c884c7ca1` [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/graph/graph.py#L89-L99)
- longest_common_subsequence `csn-python-v2-67fb0d58dc8445b95fd8340a8f65ff58a3bccef63de3c777bbaeec7f5560e217` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/longest_common_subsequence.py#L8-L40)
- prune_empty_node `csn-python-v2-e9b80994f2cc3fa8768ba96f95ba699153e1b062d7a030b7018ef3a9b5ac748f` [Pinned source](https://github.com/coldfix/udiskie/blob/804c9d27df6f7361fec3097c432398f2d702f911/udiskie/mount.py#L844-L862)
- dfs_grid `csn-python-v2-ab2732534943d557647e0e428910d260a87c64c0e5f674b3ba809e830ca529c5` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L86-L106)
- reduce_multiline `csn-python-v2-647d74e6b289adc5fc380c4a2531d2ac12315510dca39277e211738ae5d5952d` [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L166-L177)
- permutation_rank `csn-python-v2-ca1142560fb182891e25c3f3a231d7ff17afc2374953c6f92339b0fc7b2027ed` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/permutation_rank.py#L7-L26)
- tarjan `csn-python-v2-d3cc296bade6a539d16501a99f221f9bf412a6c0bd7fb7201befe86766d453d0` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L55-L104)
- binom `csn-python-v2-beb68b021858dd7e358bfef9b31ffbda6718b91910451092ef70543d3df7e82d` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L43-L52)
- filter_list_by_indices `csn-python-v2-f701e2be3662314fa91dffb31ee1c8647e4876ef25726c8cc0622b5df91c1858` [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L646-L657)

## train sign-off batch 2

Scope SHA-256 `bff603c3143575fd32bc1be6b03110fbc68cd65f5827a2d4a2cb83abfcdd7fe4`

- fast_exponentiation2 `csn-python-v2-352a67a20b92e69fe9ef8156631d8d2ec25ae00660c9500a28e87bc4827c3690` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/fast_exponentiation.py#L7-L26)
- find_multiplicity `csn-python-v2-ee952ffcf524d8e3047487728090ba11a543e5dced9ddd0d4bade321815bf8eb` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/helpers.py#L115-L137)
- maximum_border_length `csn-python-v2-3bb2f61ab5095bfe6e70fa938cfa4abc6b779c2f3a623ba1438191b046ee6af5` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/knuth_morris_pratt.py#L10-L26)
- matrix_mult_opt_order `csn-python-v2-9991613bbe04e1f9258a406173c7383fc4dfd8e724bc4b65519aaf58037bb36c` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/matrix_chain_mult.py#L9-L32)
- read `csn-python-v2-23d8150f8d2f4f26e4e40385b2158304168bb4412c2b3ad771bccb9f8545715a` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/horn_sat.py#L24-L52)
- find_cycle `csn-python-v2-2b8ee86a42abc87e26f02c7b842df2d137c3f5638e591b146863085c7687fde3` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L110-L136)
- relative_abundance `csn-python-v2-dbbd7207e14e0467fca5debb9b621faf6b25b4c39ac77860c14c5b5a7628fffd` [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L67-L92)
- backward_substitution `csn-python-v2-95f9f8f58459916c5bc7cb13263241475edb2a9e57bf6a31d8017e693f0ebc03` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L487-L506)
- split_list_by_n `csn-python-v2-4c85c1818f673a95cb525da46f6f42b40ff9bd1aacc177adfcea0d66c6c9f0ad` [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L723-L735)
- eulerian_tour_directed `csn-python-v2-2d1af5db67c15338505295355c62c4a0baf346774c503b62cf256faea58bd882` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/eulerian_tour.py#L41-L63)
- format_max_width `csn-python-v2-f86a78ebaeaf128d9250ce57fbbe182a8337b85416c98d9dc596e437f4cbfafd` [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L224-L298)
- doolittle `csn-python-v2-3967a198a30e66b5b9a08d50040e42b1f8823cdc2362c47489c68e3c84d366f1` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/_linalg.py#L14-L42)
- vector_is_zero `csn-python-v2-08004a614b1387d9e2e4ca704e509dea3354862e02f91200a28478019fce598f` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L261-L278)
- matrix_to_listlist `csn-python-v2-6313b1931ab4139f17a8dceb74960f4f18da7e5ddaca0c2fd6c9d0d8e812b355` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L223-L238)
- extract `csn-python-v2-8da883252bb41672c03c0bd1acb27270109911da510de0430e1caca56eca31f8` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/huffman.py#L29-L46)
- normalize `csn-python-v2-2896db572525066b728f4137af3b250132de44571a3a5e3c9f812ff2f3d7df89` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/knotvector.py#L69-L95)
- matrix_transpose `csn-python-v2-2cf564de2f8a381a4ec9f5c9bb84167c412d82cef6292b92b8e534df9733ac89` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L342-L360)
- matrix_multiply `csn-python-v2-3bff11910634e62cf782dcfb7a64a6e77033ed5360f5df070edd5f6ab5596d8b` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L363-L380)
- conv_to_float `csn-python-v2-b5b51e0ba5d40fd2e4326e7249dca9d5afea6be98c15e1cfd6bb6f73d27cee8c` [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L854-L874)
- normalize_ip `csn-python-v2-68f6021002dc2f1293270f2fa7eeefdb321473dfa09407ccfbf0961938626dc8` [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/ipv4.py#L72-L86)
- vector_sum `csn-python-v2-535d0762df19fcc96eee75b8d6e3df45dd40858a7abf64e3df015a27d615d4ff` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/linalg.py#L106-L122)
- parse_cigar `csn-python-v2-fa7997acbb922fcecb658dcf83db390d5358650024dd98a6941b9f2ffba2f449` [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_variation.py#L83-L91)
- combine_ctrlpts_weights `csn-python-v2-fa5b7a0cb1002a5f6eb54dc33b2d2fd7ae6a252a1b3557bb9a2ced1c6cb5b598` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L190-L214)
- bits_clear_in_range `csn-python-v2-8b76ed7a5f7fdab43c77df7c3a3a36fc7d09f80b456fa46be8c14cc6e9c85002` [Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/intervals/operations/__init__.py#L31-L40)
- double_check_attribute `csn-python-v2-4a436a3864b676e0e7e0c4ccaf3137d81a18b5587b518bd610c3f9974b2940f0` [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L199-L219)

## train sign-off batch 3

Scope SHA-256 `1d35706e531f94a9e13715c589832479deefccff9a438b8462586d33ad21476a`

- make_triple `csn-python-v2-a8538705b1a1be3c22c3290405a5f428576662cd27b895336d4d9635448e15d2` [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/baseutilities.py#L277-L288)
- complete_features `csn-python-v2-61b7eedbcdc9702824289a713899ece7f3cc171e32f8e7f85a186908aa682d90` [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/rnaseq/gtf.py#L89-L98)
- subset_sum `csn-python-v2-1223e7eab924f7e1ce0e692885fb815f4203f556848b55c44e4eb6c61eb13390` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum.py#L8-L21)
- bezout `csn-python-v2-a2035a908b07e89f0153ef95319090555739176ec3ca5821d031a779ec50d628` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L19-L29)
- eratosthene `csn-python-v2-67ff7a04eb73d1420440a23d409562d460ded0921eca4e57927d1e82060ab44b` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/primes.py#L9-L24)
- manacher `csn-python-v2-153834876e30674fcc9eeba46727af53883f02da1b74e8d7c5e35aadfc213343` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/manacher.py#L24-L51)
- dictdict_to_listdict `csn-python-v2-048222370aa2ab5af0dcf5f4ebbd68c4d4245978a6b51b2b11a85a2a96b756f7` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L275-L294)
- make_flow_labels `csn-python-v2-de06ab139f467837fa6332f510ea384b58f05fb7311aebefe7cb5ab6f8ee63e6` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L320-L336)
- extract_path `csn-python-v2-0585eb56a92e9b514d7935e559a1958dfe47b83ff6b0d715ab0dee4e37d97d79` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L300-L314)
- bellman_ford `csn-python-v2-b625354b797e28276292b13e477c97070e44e1510c5790bb44069d05a0d239d4` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/bellman_ford.py#L8-L35)
- kuhn_munkres `csn-python-v2-3744f6c664f5ffe0b633e6944878d1533498917c5388ed5f0d498db85994a68d` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/kuhn_munkres.py#L42-L104)
- sanitize_dict `csn-python-v2-3bace007b0aad0439882130f49da98e277a5093b94ddb390bf7367c9d769dda8` [Pinned source](https://github.com/PMEAL/OpenPNM/blob/0547b5724ffedc0a593aae48639d36fe10e0baed/openpnm/utils/misc.py#L267-L280)
- replace `csn-python-v2-530dc92dc668724c2298c450aa99688f19f9de6e59bb3af29b5f3c9216fe3eeb` [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/string.py#L27-L41)
- flip_ctrlpts2d `csn-python-v2-fb668ba32af3847152bd9bd0fe8a25eeee08a2583204ecb512a95ab2863d369e` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L61-L83)
- strip_end `csn-python-v2-a6bc69dd7aec078356a70ee7059084d26eb38d60219523146338cc1b402e8c8b` [Pinned source](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/hwrt/datasets/mfrdb.py#L91-L95)
- ternary_search `csn-python-v2-3d16eac5c0f7ad75ec7032477da27fd297d59fc130053e813cc508caa86ac72b` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/binary_search.py#L108-L125)
- rectangles_from_points `csn-python-v2-5ab915db26d8c13bce05b09f01302db775bfc3146643d95c52e9c279f7ff35e2` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/rectangles_from_points.py#L8-L29)
- to_multiregion `csn-python-v2-eb2f7f0c0d0a399a9565450517d4a085151f4bcb147f067666a426a77314a889` [Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/pipeline/shared.py#L261-L272)
- levenshtein `csn-python-v2-74aff7187f43204fbc979cda119a7c377fe48bfd6251ab9c45eec971fcd11587` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/levenshtein.py#L8-L25)
- bitScoreToEValue `csn-python-v2-3e673188abc5227e21bc8316ca62fc30d3a319f9ee11fc82c7a7aba6f44c9eed` [Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/dark/blast/score.py#L24-L42)
- reverse `csn-python-v2-ab27c93029da91c4c9b94eed5f48b1892b1b82f0ca99c12ec5f48c8badf3be5a` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L131-L137)
- readline `csn-python-v2-78e2e0db7f2da13e92bc0a7d963497e5c41f0aee4deb8ff09a85a9c6cd8e8366` [Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/align/maf.py#L203-L210)
- force_string `csn-python-v2-85df185c9d1e91d3668b0b11ae46b6d0af7644f7d7666a5811e90cd5f2377a0f` [Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L660-L678)
- calc_custom `csn-python-v2-322fd69af4e3d9a99cf33d5d18e75110f52b0d8ebe4baf47680c457495b64548` [Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L13-L27)
- windows_k_distinct `csn-python-v2-d5921a4b910a8673090eca699b62db2a85259fedff4e31c7d7a9d1cac3df53d7` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/windows_k_distinct.py#L8-L30)

## train sign-off batch 4

Scope SHA-256 `4887acb3821a6597c61fc135090e463206161b032321a14255b4a0530a57d9b8`

- get_protein_group_content `csn-python-v2-1078ae5c6d6653907b857aa29a3c9a367f879f2137a10df2d00c4904e3fe7dcc` [Pinned source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/actions/mslookup/proteingrouping.py#L180-L200)
- gamma `csn-python-v2-c3912c49f45b0c9b991a915edf9bbab42a054e3aae6377915de7acdb0f284c58` [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/unmerged/rpache/functions_lib.py#L252-L285)
- Chunks `csn-python-v2-6047fb538ce586b77c56c82431c81859620e44524b3d935f5e9bf50679a575d5` [Pinned source](https://github.com/rodluger/everest/blob/6779591f9f8b3556847e2fbf761bdfac7520eaea/everest/mathutils.py#L58-L78)
- generate_func_call `csn-python-v2-009b19dd2eb90a9ecfe995f57ceede543bd2f42f7c0e3b378556368b5371ac36` [Pinned source](https://github.com/dropbox/stone/blob/2e95cbcd1c48e05cca68c919fd8d24adec6b0f58/stone/backends/python_types.py#L1205-L1225)
- select_nodeids `csn-python-v2-fc979dea6ed1df9ffb97fac15d466e0ad9be9b17be28087f75f2653755e3124b` [Pinned source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L12-L37)
- dump_uvarint_b_into `csn-python-v2-7dad137d718f89181e22aa029423159e5fe8c1b99125c2ce5925486e8398e1da` [Pinned source](https://github.com/ph4r05/monero-serialize/blob/cebb3ba2aaf2e9211b1dcc6db2bab02946d06e42/monero_serialize/core/int_serialize.py#L75-L90)
- describe_list_indices `csn-python-v2-86119254f9234bec73b998f9cbcf9b7f82bc560a5f25f25f177b7226bb91c915` [Pinned source](https://github.com/MIT-LCP/wfdb-python/blob/cc8c9e9e44f10af961b7a9d8ae03708b31ac8a8c/wfdb/io/_signal.py#L1766-L1795)
- find_ss_regions `csn-python-v2-e355f88948cd35512bd4ccf156b24de8cd432ff9e7bc6157a88b5105e58b1568` [Pinned source](https://github.com/woolfson-group/isambard/blob/ebc33b48a28ad217e18f93b910dfba46e6e71e07/isambard/external_programs/dssp.py#L286-L335)
- clean_names `csn-python-v2-8e4247f8cd7769f3daaefc8c6162837abf0cd0a521318b03a1344255941058f9` [Pinned source](https://github.com/lowandrew/OLCTools/blob/88aa90ac85f84d0bbeb03e43c29b0a9d36e4ce2a/biotools/fasta.py#L4-L37)
- bbox_vert_aligned `csn-python-v2-410e154a3bd428904401c93db815146e2631c2c3e7d3bfdb2cbe255b6b656633` [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/utils/utils_visual.py#L59-L72)
- strlimit `csn-python-v2-61044272a82e54dfa86b2a363929873f7c25d3acc79b429096a797dec1b890f6` [Pinned source](https://github.com/wummel/dosage/blob/a0109c3a46219f280e6e5e77183674e40da0f304/dosagelib/util.py#L546-L561)
- guess_mime_type `csn-python-v2-f054beccc74e8a78d17b9083437150cf7521bd236f8a4a79ad37a02457dfc5a9` [Pinned source](https://github.com/yyuu/botornado/blob/fffb056f5ff2324d1d5c1304014cfb1d899f602e/boto/utils.py#L678-L703)
- val_to_mrc `csn-python-v2-15899fb70a28224e2d447f06f3c33457d023fb2f303f63463aae6937517a0add` [Pinned source](https://github.com/WebarchivCZ/WA-KAT/blob/16d064a3a775dc1d2713debda7847ded52dd2a06/src/wa_kat/convertors/mrc.py#L116-L133)
- path_pieces `csn-python-v2-db0b7c5d7129db76fa4f1994b3db17c65ef3bf1379ab7c2a9a8d881513912265` [Pinned source](https://github.com/Autodesk/aomi/blob/84da2dfb0424837adf9c4ddc1aa352e942bb7a4a/aomi/helpers.py#L131-L137)
- split_stable_id `csn-python-v2-c79a9d9ca438de0fedb1211a9c1ffdda4cd77af858044a9f025034946781b251` [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/parser/models/utils.py#L20-L34)
- parse_range_pairs `csn-python-v2-bbb56f48c5df878d0e940cfd4bbb7bc985ce1c9fae530fecb916a38c46bf0553` [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/general/strutil.py#L22-L33)
- santalucia98_corrections `csn-python-v2-f24a6e5eded2bbb38e13c630befbcf3f5c1a5b583397ec7de544fd1c67c2fe1e` [Pinned source](https://github.com/klavinslab/coral/blob/17f59591211562a59a051f474cd6cecba4829df9/coral/analysis/_sequence/melting_temp.py#L196-L225)
- get_measurements `csn-python-v2-dd630cfa974181ab6aa75787f49da445b4e6572c6892eaf2157ebb43e2bf4791` [Pinned source](https://github.com/PolyJIT/benchbuild/blob/9ad2ec54d96e97b642b1f06eddcbad9ba7aeaf58/benchbuild/likwid.py#L126-L152)
- load_config_vars `csn-python-v2-96e8907e71048aa17cf77c12dbd3ef9c0d7e30089b14c3a442f978deb459079b` [Pinned source](https://github.com/Shapeways/coyote_framework/blob/cb29899b984a21d56bf65d0b1d907073948fe16c/coyote_framework/config/abstract_config.py#L100-L116)
- tokenize_akkadian_signs `csn-python-v2-6282e810ff3ec6c4810f2e7592bcd1e6e665ba28cc95bd58144b1901d26e6843` [Pinned source](https://github.com/cltk/cltk/blob/ed9c025b7ec43c949481173251b70e05e4dffd27/cltk/tokenize/word.py#L158-L232)
- mask_reduce `csn-python-v2-56e71663e9259ddd6887e10c5281e151e5551947740eb805cf232e2f08bc0908` [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_array.py#L379-L402)
- get_email_content `csn-python-v2-84bac6af55734d8b6206a53088f7738c8dfede97f6d504e59bd1c2f2c6bd9ba0` [Pinned source](https://github.com/sirfoga/pyhal/blob/4394d8a1f7e45bea28a255ec390f4962ee64d33a/hal/internet/email/utils.py#L6-L14)
- get_spec_list `csn-python-v2-7511c998b5175015764db7882312636e5191f9a0f216051f77aa34efaae5cb88` [Pinned source](https://github.com/PlaidWeb/Publ/blob/ce7893632ddc3cb70b4978a41ffd7dd06fa13565/publ/image/__init__.py#L235-L247)
- create_primes `csn-python-v2-251a4a7100d39324211900d2a2f515c3f84fe8e41995f25b67f9aef15a47f974` [Pinned source](https://github.com/jonathf/chaospy/blob/25ecfa7bf5608dc10c0b31d142ded0e3755f5d74/chaospy/distributions/sampler/sequences/primes.py#L17-L48)
- permutation_from_disjoint_cycles `csn-python-v2-17bb33ffe895e2a898200d1f61cef7862426b0de6ccccd0e22779ad083692350` [Pinned source](https://github.com/mabuchilab/QNET/blob/cc20d26dad78691d34c67173e5cd67dcac94208a/src/qnet/utils/permutations.py#L100-L119)

## train sign-off batch 5

Scope SHA-256 `0a4b189744da114f510d29a2d8345929ccaf36b4f939a20ded9a46a7bcdba66e`

- list_replace `csn-python-v2-679a5e3cee7e8d7286f037e34e8e334e472417a83799db01b0802d70cde0c4fc` [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/utils.py#L193-L203)
- permutation_from_block_permutations `csn-python-v2-96780c6885afc448c188a124c0b92f831e661211733b80555ae5cbf4871ed62a` [Pinned source](https://github.com/mabuchilab/QNET/blob/cc20d26dad78691d34c67173e5cd67dcac94208a/src/qnet/utils/permutations.py#L166-L184)
- extract_name_max_chars `csn-python-v2-0e369718bb1b4e54f1e3dc9041f3b4c53b7357f45dbc4f904ea7bda39d3b1e08` [Pinned source](https://github.com/sirfoga/pyhal/blob/4394d8a1f7e45bea28a255ec390f4962ee64d33a/hal/files/models/system.py#L117-L130)
- dict_fields `csn-python-v2-db55d23ee7b475287c1beb137ad2e891f2d7bfa4d530121b4c88d953ab813667` [Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/search/esmappings.py#L332-L352)
- datetime_to_iso `csn-python-v2-a44f2522ead1bf508b2cb54272bf20179d62060dd892f91d6794a1a182273f6e` [Pinned source](https://github.com/sentinel-hub/sentinelhub-py/blob/08a83b7f1e289187159a643336995d8369860fea/sentinelhub/time_utils.py#L71-L86)
- match_config `csn-python-v2-c4b8861744c9ce92f1a3a45234c00dbe594337a48cd0a71c6785c5882e89b177` [Pinned source](https://github.com/coldfix/udiskie/blob/804c9d27df6f7361fec3097c432398f2d702f911/udiskie/config.py#L159-L174)
- buff_internal_eval `csn-python-v2-4ef2b7c47562a97fe2d66b5fbd13ea72b33be0d74e5ab9b614d04f4eb47b8398` [Pinned source](https://github.com/woolfson-group/isambard/blob/ebc33b48a28ad217e18f93b910dfba46e6e71e07/isambard/optimisation/optimizer.py#L47-L67)
- topological_order_dfs `csn-python-v2-74cd24d5421aae1df93de6bce0378aacc8c3f9db56c91dcd800ba8bb89278633` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/topological_order.py#L8-L34)
- dependencies_order_of_build `csn-python-v2-1f9f483bdc4ed9e0078cf0fe520823d8f8301c846f0425c2693cdf29588c2d99` [Pinned source](https://github.com/raiden-network/raiden/blob/407ba15c72074e9de88771d6b9661ff4dc36bef5/raiden/network/rpc/client.py#L232-L262)
- tag_check_function `csn-python-v2-08c167671eaa70aa072360413c3f5d25b929f6163721463fc63f8e15cc10cf56` [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/client/docker_util.py#L37-L54)
- line_line_intersect `csn-python-v2-d6a636e515619d27f8e9133e7813ae4603e49e70a3e8cdd72023998529ed4d2b` [Pinned source](https://github.com/geophysics-ubonn/crtomo_tools/blob/27c3e21a557f8df1c12455b96c4c2e00e08a5b4a/src/grid_extralines_gen_decouplings.py#L116-L137)
- averaging `csn-python-v2-2906c4d3de2f6967e01ad7d8caffc83ad8842148ae664dabc0b86f0fbae18cfc` [Pinned source](https://github.com/sibirrer/lenstronomy/blob/4edb100a4f3f4fdc4fac9b0032d2b0283d0aa1d6/lenstronomy/Util/util.py#L244-L256)
- index_labels `csn-python-v2-3d9b84e09479d7df6cf6351dca41241e94631f8a432ae03d0f4b5d1029072139` [Pinned source](https://github.com/craffel/mir_eval/blob/f41c8dafaea04b411252a516d1965af43c7d531b/mir_eval/util.py#L13-L52)
- dump_with_fn `csn-python-v2-b6192e4665dec56c8e938b6e352fb78a4d953d15e480035bcc068e08c5899c9f` [Pinned source](https://github.com/ssato/python-anyconfig/blob/f2f4fb8d8e232aadea866c202e1dd7a5967e2877/src/anyconfig/backend/base.py#L577-L592)
- doc_unwrap `csn-python-v2-e06048194facf317723f605237fc3039b9d68d82bc099e43a3769bcee6246bf2` [Pinned source](https://github.com/dropbox/stone/blob/2e95cbcd1c48e05cca68c919fd8d24adec6b0f58/stone/ir/data_types.py#L524-L547)
- to_long_format `csn-python-v2-8598c1e554c15e343a0a51ce855201e83da68c1ce1ec4f7c4c0f101e0ad5f1a3` [Pinned source](https://github.com/CamDavidsonPilon/lifelines/blob/bdf6be6f1d10eea4c46365ee0ee6a47d8c30edf8/lifelines/utils/__init__.py#L1098-L1120)
- mounts `csn-python-v2-508880e0f611e835631581a2e926aaad95d1008fd8df8fca77b8a7dd273fe904` [Pinned source](https://github.com/PolyJIT/benchbuild/blob/9ad2ec54d96e97b642b1f06eddcbad9ba7aeaf58/benchbuild/utils/uchroot.py#L128-L145)
- get_uniprot_evidence_level `csn-python-v2-2761c43783b71a9212efc45c192222373bc6b3fe7ac527bc914db0e02262aad4` [Pinned source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/readers/fasta.py#L119-L131)
- invert_permutation `csn-python-v2-707ec765896da1cbf58e07b93c1297dfa2b3f0ece3fd41d7890e25237498e348` [Pinned source](https://github.com/mabuchilab/QNET/blob/cc20d26dad78691d34c67173e5cd67dcac94208a/src/qnet/utils/permutations.py#L32-L39)
- set_custom_boundary `csn-python-v2-e6431dbba2ca463b9f680d250a72d482c380880c43809fc217aa9fa52b337c20` [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/parser/spacy_parser.py#L273-L288)
- get_ranks `csn-python-v2-21676b40bc922f036714990ab4d0ea20ff66c8e847240565976dbecf7db0e312` [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/unmerged/rpache/functions_lib.py#L237-L249)
- setTabURLs `csn-python-v2-6211d4dd6107b4ed6db2da08044da25fad6e609e4f29cbdd303e48b22afd828f` [Pinned source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/webnav.py#L147-L162)
- arg_type_to_string `csn-python-v2-a7c54544449045749685c86d21980692c79da9d912ec09487c058feae7521978` [Pinned source](https://github.com/sernst/cauldron/blob/4086aec9c038c402ea212c79fe8bd0d27104f9cf/cauldron/docgen/conversions.py#L1-L22)
- condensed_coords `csn-python-v2-3ce9e18be20f97fba66a8b0f7277c50b935c08eadc14c24fc231b0882f974e5f` [Pinned source](https://github.com/cggh/scikit-allel/blob/3c979a57a100240ba959dd13f98839349530f215/allel/stats/distance.py#L255-L288)
- translate_job_state `csn-python-v2-282bad6a2157f2e036cd532ddb20b96c91bbd92defee4f0b47db5bec2a52df48` [Pinned source](https://github.com/gbowerman/azurerm/blob/79d40431d3b13f8a36aadbff5029888383d72674/azurerm/amsrp.py#L915-L940)

## train sign-off batch 6

Scope SHA-256 `f82e5ec64c22b7a5dea59ad1f3f7e7e45bb3ee3b524f5907a20e49c678c3c3b4`

- blum_blum_shub `csn-python-v2-fa98dd3b3b63e379bbacbf4c48707b4f5cf397e5636cfad392387c5f7e1078d4` [Pinned source](https://github.com/sirfoga/pyhal/blob/4394d8a1f7e45bea28a255ec390f4962ee64d33a/hal/maths/primes.py#L112-L135)
- remove_port `csn-python-v2-f856fad01fbfa3febbb073c5f86bdb3b5a29573812db71c9ce8dd7087ed39863` [Pinned source](https://github.com/twilio/twilio-python/blob/c867895f55dcc29f522e6e8b8868d0d18483132f/twilio/request_validator.py#L27-L37)
- to_unicode `csn-python-v2-452d192a24a6c65bcd26ebbd245d5445484db4b2ca3a79b13aa9c637b235d707` [Pinned source](https://github.com/scanny/python-pptx/blob/d6ab8234f8b03953d2f831ff9394b1852db34130/pptx/compat/python3.py#L31-L39)
- select_icons `csn-python-v2-f0736d270b56665b31642e895e0f7c4b59ec380d6d571fd87d0fd78d2b9bea37` [Pinned source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L183-L205)
- intersperse `csn-python-v2-af3a5d23a55d5bf1a82f127cdedac49fd1ba9d6030bccd2df7000d22ed4d33ea` [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_list.py#L55-L72)
- find_snapshot_schedule_id `csn-python-v2-d709675531068bec4473716ebd98cc9440b549b77896b498ba0cc8a5c522aa2e` [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L409-L422)
- latexify_u3col `csn-python-v2-919179c00ca1cef10d6f368680cca3c541e424d509273dcf3cbffa43f913e8c2` [Pinned source](https://github.com/pkgw/pwkit/blob/d40957a1c3d2ea34e7ceac2267ee9635135f2793/pwkit/latex.py#L195-L213)
- get_sub_dim `csn-python-v2-a441f4fa7b943a4092be77f221d91d45da222ea2827940a5b3fe57278a4b2a88` [Pinned source](https://github.com/dshean/pygeotools/blob/5ac745717c0098d01eb293ff1fe32fd7358c76ab/pygeotools/lib/iolib.py#L164-L196)
- get_formatted_rule `csn-python-v2-0222e626575be4b06c91ec3f59a423c20306816445f73e79f8e71e108be84f4e` [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/CLI/firewall/edit.py#L108-L132)
- generate_labels `csn-python-v2-f064151327515280a40a56f78b3a75142adbe6a090bad92943f695392f6ceadf` [Pinned source](https://github.com/craffel/mir_eval/blob/f41c8dafaea04b411252a516d1965af43c7d531b/mir_eval/util.py#L55-L73)
- generate_key `csn-python-v2-bd24b09a7ab971f0ef72a544112cac7a0e3ae765967206f063129d0732f90a74` [Pinned source](https://github.com/learningequality/ricecooker/blob/2f0385282500cb77ef2894646c6f9ce11bd7a853/ricecooker/classes/files.py#L51-L61)
- basis_function_ders_one `csn-python-v2-08e9ef02abba9dae31053fd911875520d5a284edc9dcd32d1e7c71d0c04d6563` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/helpers.py#L384-L477)
- get_module_plugins `csn-python-v2-65323cc95becd4dcad6ff5c8b2ad52d4658572dd634f0bd222814b0d689105c5` [Pinned source](https://github.com/wummel/dosage/blob/a0109c3a46219f280e6e5e77183674e40da0f304/dosagelib/loader.py#L73-L91)
- assert_is_lat `csn-python-v2-0ad2d9b18565111314e3d720a50e6e5867bd18142b475900b7afd49167f50713` [Pinned source](https://github.com/csparpa/pyowm/blob/cdd59eb72f32f7238624ceef9b2e2329a5ebd472/pyowm/utils/geo.py#L12-L24)
- f_measure `csn-python-v2-c00004fe960d5a430fe2209f9b23170b862d564f3abb36fb1d9b5ec1052645c0` [Pinned source](https://github.com/craffel/mir_eval/blob/f41c8dafaea04b411252a516d1965af43c7d531b/mir_eval/util.py#L211-L234)
- usernameFromRequest `csn-python-v2-fb833fc3f45db7ec2825b00b3919367a99661ffdd80b94b1f924bd9801b08377` [Pinned source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/websession.py#L34-L47)
- get_location_id `csn-python-v2-22eeb385572d49e10ed7a369ac702796d892419d34571d26b2255df4ce4e1b9c` [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L91-L104)
- patch_uri `csn-python-v2-e08aafecbc8758756958bfc0b07d648f8e08d123cb05eda06e35d9553b3ece2e` [Pinned source](https://github.com/eandersson/amqpstorm/blob/38330906c0af19eea482f43c5ce79bab98a1e064/amqpstorm/compatibility.py#L132-L147)
- listdict_to_listlist_and_matrix `csn-python-v2-c3d50d09b5745d53f6790c7d07ee84d78ab5b66ec8fdbb8a31165b2302a17fe0` [Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L257-L272)
- prettify `csn-python-v2-decebf6f9f58b889495c4997d518c9db09762216c3a3f7ac9c926144f47366b4` [Pinned source](https://github.com/SoCo/SoCo/blob/671937e07d7973b78c0cbee153d4f3ad68ec48c6/soco/utils.py#L88-L103)
- parse_route_name_and_version `csn-python-v2-a72fdb61a88811d8a77389b7f6c6f403a1e9141be9470bdb3144dc22c46f1e49` [Pinned source](https://github.com/dropbox/stone/blob/2e95cbcd1c48e05cca68c919fd8d24adec6b0f58/stone/frontend/ir_generator.py#L127-L144)
- get_scaled_bounds `csn-python-v2-c7af570d8d5f719e6b5f1881a9f677873e50021beb5cb9f64f4bbd2c465b19fa` [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/artists/_helpers.py#L444-L492)
- sign_tx `csn-python-v2-bc6c1b807e3f478d2b3defd571d366982b4788b807a9941506fbc692c7db2119` [Pinned source](https://github.com/richardkiss/pycoin/blob/1e8d0d9fe20ce0347b97847bb529cd1bd84c7442/pycoin/coins/tx_utils.py#L113-L131)
- build_node `csn-python-v2-db9e92e230d8369c83891efb1ad97798deaf1b6e79fe0f30b153c3d2701836da` [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/utils/utils_parser.py#L1-L20)
- confirm `csn-python-v2-b77a38b2d3811f9dad34c88df9227eeaf789dfebf04727cab0c9cbd8d94e6887` [Pinned source](https://github.com/sernst/cauldron/blob/4086aec9c038c402ea212c79fe8bd0d27104f9cf/cauldron/cli/interaction/query.py#L7-L28)

## train sign-off batch 7

Scope SHA-256 `066835b195dae40145ce94ddcb004bed09cdaa65e09b5183f391fbc32148f239`

- find_endurance_tier_iops_per_gb `csn-python-v2-98e60865b5d195acd89075dbf24a559119d53d2fe0f1cc42ae796156c3d70307` [Pinned source](https://github.com/softlayer/softlayer-python/blob/9f181be08cc3668353b05a6de0cb324f52cff6fa/SoftLayer/managers/storage_utils.py#L171-L191)
- create_container_definition `csn-python-v2-819461304fa77693a23b9430653c11a7e1d30b8144d13e688dca0f5746e708b2` [Pinned source](https://github.com/gbowerman/azurerm/blob/79d40431d3b13f8a36aadbff5029888383d72674/azurerm/container.py#L7-L33)
- in_labelset `csn-python-v2-695762a4d3b94e073a9f1acc8e029f10b7c25093b35b6df72c883640172d1d38` [Pinned source](https://github.com/delph-in/pydelphin/blob/7bd2cd63ab7cf74803e1d6547b9ebc014b382abd/delphin/mrs/query.py#L313-L326)
- joint_shape `csn-python-v2-d15502654c2e18f29973a72427b3fab295ce71ebfd33bf70d136577907f2e4d7` [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_array.py#L160-L179)
- pop_option `csn-python-v2-6683cbf4c7115f4ce9cf746efad559d2d39e795274bc9cd759b1174a4d897cae` [Pinned source](https://github.com/pkgw/pwkit/blob/d40957a1c3d2ea34e7ceac2267ee9635135f2793/pwkit/cli/__init__.py#L350-L372)
- chunk_list `csn-python-v2-784d6c9c2918326c487852ba69e5dbedda4762fb641ef2053e1c31e60fb407b3` [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/utils.py#L122-L130)
- samtoolsMpileup `csn-python-v2-108bfd894add7896c5c230a5fd9bf4c7ec200cf9c3e8ccac64031b15815407be` [Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/bin/compare-consensuses.py#L37-L49)
- generate_ctrlpts_weights `csn-python-v2-a6d7152e8fd3fc54f1d7be2ca4ba8e004347b0fd3985bd67d08f2b5581858f63` [Pinned source](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/geomdl/compatibility.py#L139-L160)
- dict_replace `csn-python-v2-447304229f6f40893c5ff70a9c71d8d6e3ccd617ef7b1e724da16e1b8a69f49a` [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/utils.py#L206-L215)
- summarize `csn-python-v2-eae5151c43024708d06199ee14e0d2c60f79d452f38bbb3385a1030bee537097` [Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/util/report.py#L60-L75)
- tee `csn-python-v2-766f7011ef80f9192c131960c81171f090993592481039e78e1a078d87ef23bf` [Pinned source](https://github.com/Kortemme-Lab/klab/blob/6d410ad08f1bd9f7cbbb28d7d946e94fbaaa2b6b/klab/process.py#L26-L66)
- status_is `csn-python-v2-322b4d3a928492457a069804832ce535da5a3eb26f6c826b8f29c43e22d45ed1` [Pinned source](https://github.com/csparpa/pyowm/blob/cdd59eb72f32f7238624ceef9b2e2329a5ebd472/pyowm/utils/weatherutils.py#L8-L25)
- try_until_succeed `csn-python-v2-64b930f2c33ebf3d92ab1d4640b78149a37c43dd744d250dbdc7f1b1b69cfbba` [Pinned source](https://github.com/MacHu-GWU/angora-project/blob/689a60da51cd88680ddbe26e28dbe81e6b01d275/angora/gadget/controlflow.py#L27-L51)
- vcfutilsConsensus `csn-python-v2-619effc23907b02f5076ba15d7f305dfe3befb71ad1d1d8b0d5bdeff49466b8e` [Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/bin/compare-consensuses.py#L116-L130)
- has_missing_break `csn-python-v2-0ca746a900b131469bcd01c974090f7f87f4fa4e9d0a593a88c7c38e57f5f883` [Pinned source](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/hwrt/segmentation/segmentation.py#L718-L738)
- extract_code `csn-python-v2-424b027b66f905cc67f022f2ab2be55ba4769918df3b5eb53b519ba24817d2c5` [Pinned source](https://github.com/gbowerman/azurerm/blob/79d40431d3b13f8a36aadbff5029888383d72674/docs/py2md.py#L7-L30)
- set_cors_config `csn-python-v2-1db90ed9f9b876e6e71dd2576ea09fb6a0dc9d4eecaeabc2f37efdc0e2e3d092` [Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/ext.py#L294-L306)
- luhn_checksum `csn-python-v2-1759170033263d9fd3489dc13b39f19f974a6b9d762c71d1712e80d663cafc2d` [Pinned source](https://github.com/lk-geimfari/mimesis/blob/4b16ee7a8dba6281a904654a88dbb4b052869fc5/mimesis/shortcuts.py#L14-L26)
- format_stack_frame `csn-python-v2-24022adedb00c25ab71398e630561014af33b2877078685cc153a9917c444ee7` [Pinned source](https://github.com/sernst/cauldron/blob/4086aec9c038c402ea212c79fe8bd0d27104f9cf/cauldron/render/stack.py#L37-L64)
- coalesce `csn-python-v2-43bc34471d5092731e1dd03afbc9bf89f4182016f49eb9047a535e76b115a902` [Pinned source](https://github.com/petl-developers/petl/blob/1d33ca055f7e04e0d28a772041c9fd30c8d415d6/petl/util/misc.py#L126-L143)
- get_attrib `csn-python-v2-0e3152dd5096c31ba5c660204df048597bc8d72bfbbedcda62893d08df0b3d7a` [Pinned source](https://github.com/rosenbrockc/fortpy/blob/1ed0757c52d549e41d9d44bdea68cb89529293a5/fortpy/utility.py#L2-L15)
- getSelectedTab `csn-python-v2-c840cc50270fb712745874f6256994ff6eac077022d6a544a67393be4cfc5402` [Pinned source](https://github.com/twisted/mantissa/blob/53e5502aba23ce99be78b27f923a276593033fe8/xmantissa/webnav.py#L164-L198)
- get_delimited_string_from_list `csn-python-v2-cf4aa8af5805bb9af84feb407db15dc68c5cead51ddd7fbbe6dcc247e7539c2b` [Pinned source](https://github.com/Shapeways/coyote_framework/blob/cb29899b984a21d56bf65d0b1d907073948fe16c/coyote_framework/mixins/stringconversion.py#L17-L37)
- parse_top_output `csn-python-v2-f0a88a7682168fe4bf2e1dea9a49b53c20bfb0716f24e7a3c0231eb2b0132632` [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/client/cli.py#L326-L346)
- get_commands_from_commanddict `csn-python-v2-5e67cdbe559c34b1fbe6d2a8f6f8fb7b16b99ecb4c60f36337140fba45430605` [Pinned source](https://github.com/SeattleTestbed/seash/blob/40f9d2285662ff8b61e0468b4196acee089b273b/seash_helper.py#L1047-L1078)

## train sign-off batch 8

Scope SHA-256 `e908bc668ec8a4222ec4ba29f66377c1c4e0a7076834777055aa9ab873620086`

- count_protein_group_hits `csn-python-v2-a24cb523a069fb94ad36f21c53487f5f9afc7f939ae95f23549a5dee51301cc4` [Pinned source](https://github.com/glormph/msstitch/blob/ded7e5cbd813d7797dc9d42805778266e59ff042/src/app/actions/mzidtsv/proteingrouping.py#L57-L68)
- print_tree_recursive `csn-python-v2-6abab6a2b58fcb9d5ee65aef7a06d3b0811d7b8008a04057a9ffcb4709d2dd5f` [Pinned source](https://github.com/djgagne/hagelslag/blob/6fb6c3df90bf4867e13a97d3460b14471d107df1/hagelslag/util/output_tree_ensembles.py#L72-L116)
- norm_shape `csn-python-v2-a91bdf0466f1abf9333764eee6f617c072b9f2fa9ba877b48b1b97d4cd7e88c0` [Pinned source](https://github.com/dshean/pygeotools/blob/5ac745717c0098d01eb293ff1fe32fd7358c76ab/pygeotools/lib/malib.py#L1954-L1979)
- try_ntimes `csn-python-v2-03d619702fc518deb4e50d4c03136c1cc8fc193b3bd4e878423cfff0df238186` [Pinned source](https://github.com/MacHu-GWU/angora-project/blob/689a60da51cd88680ddbe26e28dbe81e6b01d275/angora/gadget/controlflow.py#L53-L81)
- fix_jp2_image `csn-python-v2-9424cd53b1d9a854db7c387e71de7e34ffd8a403d0fbf12bc1c500f053ad20bb` [Pinned source](https://github.com/sentinel-hub/sentinelhub-py/blob/08a83b7f1e289187159a643336995d8369860fea/sentinelhub/io_utils.py#L344-L365)
- primary_container_name `csn-python-v2-309c1595dae68c4697d2e0329cad79adbcf206c5f2cd976798198932c7254322` [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/client/docker_util.py#L57-L77)
- mention_to_tokens `csn-python-v2-97bfd3aa852a0258a2eb3f44632e5da03c4fbe078c1ef0d882656edfeb9b565c` [Pinned source](https://github.com/HazyResearch/fonduer/blob/4520f86a716f03dcca458a9f4bddac75b4e7068f/src/fonduer/learning/disc_models/utils.py#L38-L52)
- get_instance_volumes `csn-python-v2-ec70df785b8e4075781c53ebbb6c7cf3a9f456f090447de98193d95c37898bc9` [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/policy/utils.py#L81-L99)
- get_gene_seqs `csn-python-v2-7b4b8bce25165696c407eed4c4331a581171a15ad55082a92fc95e6cee4c2a26` [Pinned source](https://github.com/OLC-Bioinformatics/sipprverse/blob/d4f10cdf8e1a39dac0953db61c21c97efc6006de/pointfinder/PointFinder.py#L10-L23)
- pop_kwargs_with_prefix `csn-python-v2-93333d5119c35e0834b559cd2bcfe96fb3407531a8e6ae8b5ea0e60a02370d47` [Pinned source](https://github.com/janpipek/physt/blob/6dd441b073514e7728235f50b2352d56aacf38d4/physt/plotting/common.py#L73-L87)
- merge_dependency_paths `csn-python-v2-ab41bffb1e9b7814cdf40d1d233926566e81f206a2eca6505834a0bc35a6d9f1` [Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/state/utils.py#L5-L35)
- palindrome `csn-python-v2-d641c8c56c7b6e42854abdc08dd301670e6392e21f8ff42afbb214bc06b09ee2` [Pinned source](https://github.com/klavinslab/coral/blob/17f59591211562a59a051f474cd6cecba4829df9/coral/sequence/_sequence.py#L444-L465)
- valid_index `csn-python-v2-f3ef3fd7da2dd2bedefacad4eaedda11b13972cea5795c7d2cc82cee9afcce48` [Pinned source](https://github.com/wright-group/WrightTools/blob/80d3ddd5074d8d5c1bc03fd5a0e0f10d4b424aeb/WrightTools/kit/_array.py#L347-L376)
- pow4 `csn-python-v2-99d9b079963f71082138a5f90028c345d66f8fba9c36dea3f50903bf30758929` [Pinned source](https://github.com/Microsoft/nni/blob/c7cc8db32da8d2ec77a382a55089f4e17247ce41/src/sdk/pynni/nni/curvefitting_assessor/curvefunctions.py#L152-L168)
- toStringDuration `csn-python-v2-b0e4d67c53840c468b6dfcb884314415f00d6ad8c50b46c667dec0621081a749` [Pinned source](https://github.com/NASA-AMMOS/AIT-Core/blob/9d85bd9c738e7a6a6fbdff672bea708238b02a3a/ait/core/util.py#L378-L396)
- dr_hill_zero_background `csn-python-v2-adad343e375b44c4c23b5d8eec33c0bec85d1da216a398de548fca819c7b7a8e` [Pinned source](https://github.com/Microsoft/nni/blob/c7cc8db32da8d2ec77a382a55089f4e17247ce41/src/sdk/pynni/nni/curvefitting_assessor/curvefunctions.py#L110-L125)

## validation sign-off batch 1

Scope SHA-256 `d0bd0d2733869a36f943dd209ec0ae626c310a9572bba4f8f3b4df0d169e0bcd`

- str_time_to_day_seconds `csn-python-v2-62dfbadd585d539cc09ee7a14dea32b938caa7b2d5a3e830e03067c9483ea302` [Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L204-L212)
- unflatten `csn-python-v2-7156f7486fe3f3ee73e8baad8759d0c8ccb5e7b834305f02bc65e1d30109f424` [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/flatten.py#L51-L85)
- inversion_psf_shape_tag_from_inversion_psf_shape `csn-python-v2-daa31eb4a56d098c545362157ed6a3aa497502ab90d7ef677e4d40974f0c1a6a` [Pinned source](https://github.com/Jammy2211/PyAutoLens/blob/91e50369c7a9c048c83d217625578b72423cd5a7/autolens/pipeline/tagging.py#L73-L88)
- flatten `csn-python-v2-ed9f3453425c7c30a1addc726dd80268defb108c9260db18c600da43f3bcd97e` [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/flatten.py#L1-L48)
- parse_defines `csn-python-v2-6257f9697e8a11657aa977d28cceb877646534e92692abd65038610c81e3463e` [Pinned source](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/acts.py#L229-L244)
- list_move_to_front `csn-python-v2-5857dbb4e5330d4bb44108cc24089fb45b0ed20f4eb2c6e783430ca51af83107` [Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/swhlab/common.py#L125-L131)
- queen_constraint `csn-python-v2-b7c113c2fb76166ec9c65b5693a052459903edff7e4cf7f19886681b6656e023` [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/csp.py#L392-L395)
- to_triplets `csn-python-v2-623814372b446bc14b8a51d6b56a13f37705881ed95ca58b3b47cfb64a2267ce` [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/colors/make.py#L76-L94)
- forwardSlash `csn-python-v2-c7d790d90fd6901beeb7cb582c7047578cf8f6eb97798e495922670322d8c186` [Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L625-L629)
- class_name `csn-python-v2-41fc9d98d025cbd068ea44afd2c05b488fffe8875605f9c355de2716250fdddc` [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/class_name.py#L1-L9)
- fill `csn-python-v2-a510194ab6ad2507ace3269012755b3c464f6b1496bea4207977a2c2cb88f89d` [Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/layout/geometry/strip.py#L22-L30)
- histogram `csn-python-v2-7b649512bed4e0785f51045cc45f428762972f7804a5e35e837f0837429e418c` [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L432-L443)
- memoize `csn-python-v2-4af78201885b09771c3eb5658b66d0a75c4b9b0bfa1de8d2982dcb2191f765df` [Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L606-L624)
- groupsFromKey `csn-python-v2-ff0b8b109c6c7134b9a19dd81d7d3e72bf1043dd916b1273782fe326fe2bd9e3` [Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L562-L586)
- get_sinks `csn-python-v2-54f2e09154ead1a0d64a80a7777229e4a6161716dbcc8e81af3746021a7898f8` [Pinned source](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/build.py#L344-L355)
- enumeration `csn-python-v2-a8ff9b082ca8d178b4de5e9f358fb9db51d5f7a84d081cc6ea98dbd03a78b68b` [Pinned source](https://github.com/alimanfoo/csvvalidator/blob/50a86eefdc549c48f65a91a5c0a66099010ee65d/csvvalidator.py#L917-L940)
- hms_str_to_tuple `csn-python-v2-4baee21fa228cc3538755c59e458bd9e2476ff33a7e9c2f0446afe337a9083e1` [Pinned source](https://github.com/waqasbhatti/astrobase/blob/2922a14619d183fb28005fa7d02027ac436f2265/astrobase/coordutils.py#L150-L175)
- number_range_exclusive `csn-python-v2-6fd08f6f4d6b98f4b749c9e08ac5e6deaa3d41142e3fd0bd413128c660addb7c` [Pinned source](https://github.com/alimanfoo/csvvalidator/blob/50a86eefdc549c48f65a91a5c0a66099010ee65d/csvvalidator.py#L987-L998)
- keplermag_to_sdssr `csn-python-v2-4c847ecd37374fbf694463dacc12068d32b8781994c4418e996b44489c862ca9` [Pinned source](https://github.com/waqasbhatti/astrobase/blob/2922a14619d183fb28005fa7d02027ac436f2265/astrobase/astrokep.py#L138-L165)
- doc `csn-python-v2-7d864d585e8cb645d827d9fdc1214d63fdc56cebfe53344f533fdb064c16cf07` [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/commands/utils.py#L4-L28)
- get_text_fingerprint `csn-python-v2-cf1e1b7ee50dddd6cfa246c0d61d9a4cc6a5bd0bec27ef58c55c704abadee6d7` [Pinned source](https://github.com/MacHu-GWU/pathlib_mate-project/blob/f9fb99dd7cc9ea05d1bec8b9ce8f659e8d97b0f1/pathlib_mate/hashes.py#L8-L15)
- refetch_for_update `csn-python-v2-22a29379af202427ba8cbe2608bc2b5be1c5b9950d65366e748ddccc0f09d3f3` [Pinned source](https://github.com/cltrudeau/django-awl/blob/70d469ef9a161c1170b53aa017cf02d7c15eb90c/awl/utils.py#L46-L56)
- fnmatches `csn-python-v2-16e9bbd549d92709b4564e73b409afb825f98db3573cc363a70b771a571c8e84` [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/io/fileutil.py#L192-L204)
- sample `csn-python-v2-e0fcdfb95025d3782a8d36677122ff075e733619fc689db67e0b40a406bcab72` [Pinned source](https://github.com/peri-source/peri/blob/61beed5deaaf978ab31ed716e8470d86ba639867/peri/states.py#L20-L44)
- use `csn-python-v2-15f44888de89d758385ae43a00daa2334949e2aaf491e002f15da63fe9ef9a10` [Pinned source](https://github.com/armet/python-armet/blob/d61eca9082256cb1e7f7f3c7f2fbc4b697157de7/armet/helpers.py#L5-L18)

## validation sign-off batch 2

Scope SHA-256 `13cefbcb2ddfcaac97e11ddfaf66e84f1d4a383bc1d08c1f7e454cd84012d131`

- merge_results `csn-python-v2-9c0ece87f2174c02a23a7133a3acc1dcd7a3764ce046731d29c244c8779c5a04` [Pinned source](https://github.com/VingtCinq/python-mailchimp/blob/1b472f1b64fdde974732ac4b7ed48908bb707260/mailchimp3/helpers.py#L103-L125)
- get_args `csn-python-v2-375914001741f528e1cef03e732598635626ef65901d1a27ec91328cc4c253d4` [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/utils.py#L149-L171)
- unpack_args `csn-python-v2-7af6e65393d96628b42cc723f0a51b89cd0e45fcce54ec5a6b6b8ca00b5e3ebe` [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/basic.py#L109-L128)
- get_suggested_filename `csn-python-v2-0a07191ad807008d7896db6cf3acd20d7a94aa1a6d657e1481323aa57bf335d5` [Pinned source](https://github.com/thebigmunch/gmusicapi-wrapper/blob/8708683cd33955def1378fc28319ef37805b851d/gmusicapi_wrapper/utils.py#L304-L323)
- parse_token `csn-python-v2-2bc8a8461f4a042760f65503adef24d3ba636b2bbcc624bc1951e85604de4d5c` [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/oauth_dance.py#L152-L169)
- permission_check `csn-python-v2-72809112020752904e777f6623e47c21fe53dbf888eb99581a007c8629db35e4` [Pinned source](https://github.com/odrling/peony-twitter/blob/967f98e16e1889389540f2e6acbf7cc7a1a80203/peony/commands/utils.py#L31-L66)
- pairwise `csn-python-v2-19a27ea1ef5b1f3ece215a39444563a546a52cda1fa911852309386b2ab8a559` [Pinned source](https://github.com/lesscpy/lesscpy/blob/51e392fb4a3cd4ccfb6175e0e42ce7d2f6b78126/lesscpy/lessc/utility.py#L37-L50)
- update `csn-python-v2-de590f6111f095a740b4c899f02848b779fc2f4941c3b0a1af52f5df7d5ba35c` [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/database.py#L199-L227)
- insert_or_update `csn-python-v2-30013402c491f7b756553feb63163e98d1d3a94a47d5fca502d0fdab78355911` [Pinned source](https://github.com/dade-ai/snipy/blob/408520867179f99b3158b57520e2619f3fecd69b/snipy/database.py#L231-L258)
- parse_amc `csn-python-v2-d51fdf35fd14a6658f28c72898f7cd5b82432215460368aeff2fb9308c79eef0` [Pinned source](https://github.com/EmbodiedCognition/pagoda/blob/8892f847026d98aba8646ecbc4589397e6dec7bd/pagoda/parser.py#L486-L523)
- pretty_eta `csn-python-v2-0dc922c9376f46bc75064f92511fe4be635880db58fa484682e032a149dada46` [Pinned source](https://github.com/openai/baselines/blob/3301089b48c42b87b396e246ea3f56fa4bfc9678/baselines/common/misc_util.py#L65-L104)
- parse `csn-python-v2-3f1d7dfb025ded4807b1a796328c1aefb9a915a4d2cb17fa2e17cc2f262d0acf` [Pinned source](https://github.com/armet/python-armet/blob/d61eca9082256cb1e7f7f3c7f2fbc4b697157de7/armet/pagination.py#L12-L56)
- get_shared_secret `csn-python-v2-e7e00b0184703e6ab162ab71c4e0058d0ff89258f5f43028319a9aff55da8ad1` [Pinned source](https://github.com/xeroc/python-graphenelib/blob/8bb5396bc79998ee424cf3813af478304173f3a6/graphenebase/memo.py#L18-L37)
- dms_str_to_tuple `csn-python-v2-c8777e2387beb08267c491c70f647fd5d7dae4a375ee725c9aac9ef67813e463` [Pinned source](https://github.com/waqasbhatti/astrobase/blob/2922a14619d183fb28005fa7d02027ac436f2265/astrobase/coordutils.py#L179-L210)

## Changed prompts

### write `csn-python-v2-dce82995fd9b6007d97b03a38c85ca22205cf68e137c563c2ab5961da354441d`

[Pinned source](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/Exscript/stdlib/file.py#L118-L135)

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

Clarification: Pass filename and mode as singleton sequences, with mode 'a' or 'w', and lines as an iterable of strings. Strip each line's trailing whitespace, add one newline, and return True after writing.
```

### normalizeBoolean `csn-python-v2-522670753960b00af6794149205772c17534c13df8dd2aef60d7548c313a056b`

[Pinned source](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/Lib/fontParts/base/normalizers.py#L721-L733)

```text
Implement this Python function. Return only Python code.

def normalizeBoolean(value):

Normalizes a boolean.

* **value** must be an ``int`` with value of 0 or 1, or a ``bool``.
* Returned value will be a boolean.

Clarification: Return a bool for bool inputs and integer 0 or 1. Raise ValueError for other inputs.
```

### dfs_iterative `csn-python-v2-6b82d4a40542d527c896b4c2037ccd0a77ada703eec131e90d30a3dbb45483b5`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L25-L41)

```text
Implement this Python function. Return only Python code.

def dfs_iterative(graph, start, seen):

DFS, detect connected component, iterative implementation

:param graph: directed graph in listlist or listdict format
:param int node: to start graph exploration
:param boolean-table seen: will be set true for the connected component
      containing node.
:complexity: `O(|V|+|E|)`

Clarification: Use indexed outgoing neighbors and a mutable boolean sequence. Mark all previously unmarked reachable vertices in place, mark start immediately, and return None.
```

### part_sum `csn-python-v2-efc1db1248756b52b164aa8cf0ec15d4f56efa5e88c3acb642e393de426e72f2`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/subsetsum_divide.py#L8-L21)

```text
Implement this Python function. Return only Python code.

def part_sum(x, i=0):

All subsetsums from x[i:]

:param x: table of values
:param int i: index defining suffix of x to be considered
:iterates: over all values, in arbitrary order
:complexity: :math:`O(2^{len(x)-i})`

Clarification: Require 0 <= i <= len(x). Yield one sum per subset of the suffix, including the empty subset and repeated sums.
```

### this_and_prev `csn-python-v2-7c0146946c032336107b52fd230477f78516e35302299d2745d54b6c884c7ca1`

[Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/graph/graph.py#L89-L99)

```text
Implement this Python function. Return only Python code.

def this_and_prev(iterable):

Accept an iterator and yield adjacent pairs in earlier-then-later order. Yield nothing for fewer than two items.
```

### prune_empty_node `csn-python-v2-e9b80994f2cc3fa8768ba96f95ba699153e1b062d7a030b7018ef3a9b5ac748f`

[Pinned source](https://github.com/coldfix/udiskie/blob/804c9d27df6f7361fec3097c432398f2d702f911/udiskie/mount.py#L844-L862)

```text
Implement this Python function. Return only Python code.

def prune_empty_node(node, seen):

Recursively remove empty branches and return whether this makes the node
itself empty.

The ``seen`` parameter is used to avoid infinite recursion due to cycles
(you never know).

Clarification: Give each node a truth-tested methods collection and a mutable branches list. Use seen as a set of ancestor object IDs and leave it unchanged. A node with methods returns False immediately. Otherwise an already-seen node returns True. Visit branches in order, remove those returning True, and stop on the first False. Return True if no visited branch returns False.
```

### dfs_grid `csn-python-v2-ab2732534943d557647e0e428910d260a87c64c0e5f674b3ba809e830ca529c5`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/dfs.py#L86-L106)

```text
Implement this Python function. Return only Python code.

def dfs_grid(grid, i, j, mark='X', free='.'):

DFS on a grid, mark connected component, iterative version

:param grid: matrix, 4-neighborhood
:param i,j: cell in this matrix, start of DFS exploration
:param free: symbol for walkable cells
:param mark: symbol to overwrite visited vertices
:complexity: linear

Clarification: Use a nonempty rectangular mutable grid and valid start coordinates. Mark the start unconditionally and traverse orthogonally adjacent free cells in place. Return None.
```

### reduce_multiline `csn-python-v2-647d74e6b289adc5fc380c4a2531d2ac12315510dca39277e211738ae5d5952d`

[Pinned source](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/rdfframework/utilities/formattingfunctions.py#L166-L177)

```text
Implement this Python function. Return only Python code.

def reduce_multiline(string):

reduces a multiline string to a single line of text.


args:
    string: the text to reduce

Clarification: Convert the argument to str, split on newline, strip each line, drop empty pieces and join with single spaces.
```

### binom `csn-python-v2-beb68b021858dd7e358bfef9b31ffbda6718b91910451092ef70543d3df7e82d`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L43-L52)

```text
Implement this Python function. Return only Python code.

def binom(n, k):

Binomial coefficients for :math:`n \choose k`

:param n,k: non-negative integers
:complexity: O(k)

Clarification: Return an integer. Return 1 for k=0 and 0 for k>n.
```

### fast_exponentiation2 `csn-python-v2-352a67a20b92e69fe9ef8156631d8d2ec25ae00660c9500a28e87bc4827c3690`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/fast_exponentiation.py#L7-L26)

```text
Implement this Python function. Return only Python code.

def fast_exponentiation2(a, b, q):

Compute (a pow b) % q

:param int a b: non negative
:param int q: positive
:complexity: O(log b)

Clarification: Restrict q to at least 2, so exponent zero returns 1 consistently with modular exponentiation.
```

### read `csn-python-v2-23d8150f8d2f4f26e4e40385b2158304168bb4412c2b3ad771bccb9f8545715a`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/horn_sat.py#L24-L52)

```text
Implement this Python function. Return only Python code.

def read(filename):

Accept a text filename with no blank lines or inline comments. Skip stripped lines beginning with #. Return a list of (positive_variable_or_None, list_of_negative_variables) tuples in input order.
```

### relative_abundance `csn-python-v2-dbbd7207e14e0467fca5debb9b621faf6b25b4c39ac77860c14c5b5a7628fffd`

[Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L67-L92)

```text
Implement this Python function. Return only Python code.

def relative_abundance(coverage):

cov = number of bases / length of genome
relative abundance = [(cov) / sum(cov for all genomes)] * 100

Clarification: Use a nonempty mapping from genome to equal-length coverage sequences. Normalize each sample column independently, returning 0 for a column with sum zero. Return a new mapping of lists.
```

### extract `csn-python-v2-8da883252bb41672c03c0bd1acb27270109911da510de0430e1caca56eca31f8`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/huffman.py#L29-L46)

```text
Implement this Python function. Return only Python code.

def extract(code, tree, prefix=[]):

Extract Huffman code from a Huffman tree

:param tree: a node of the tree
:param prefix: a list with the 01 characters encoding the path from
                the root to the node `tree`
:complexity: O(n)

Clarification: Use two-element lists for internal nodes and hashable symbols for leaves. Write symbol-to-bit-string entries into code in place, restore prefix, and return None.
```

### downsample `csn-python-v2-e617ae688cb8d990b43e8ecdf6266dbef33f172d29dc3ec1758844bfc7f85c06`

[Pinned source](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/wandb/util.py#L637-L652)

```text
Implement this Python function. Return only Python code.

def downsample(values, target_length):

Downsamples 1d values to target_length, including start and end.

Algorithm just rounds index down.

Values can be any sequence, including a generator.

Clarification: Accept a finite iterable and integer target_length greater than 1. Return a list, retaining all values when shorter than the target and otherwise using floor(i*(n-1)/(target_length-1)) for each index.
```

### parse_cigar `csn-python-v2-fa7997acbb922fcecb658dcf83db390d5358650024dd98a6941b9f2ffba2f449`

[Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_variation.py#L83-L91)

```text
Implement this Python function. Return only Python code.

def parse_cigar(cigar):

For valid CIGAR strings limited to M, I and D, return a list of (integer count, operation letter) tuples,.
```

### is_autosomal `csn-python-v2-3b77fb1ac229827acfd40b24055231d20877c4d8ae0ec9d40a0bd41c28b46950`

[Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/heterogeneity/chromhacks.py#L11-L22)

```text
Implement this Python function. Return only Python code.

def is_autosomal(chrom):

Keep chromosomes that are a digit 1-22, or chr prefixed digit chr1-chr22
    

Clarification: Restrict inputs to canonical chromosome strings '1' through '22' or 'chr1' through 'chr22', or canonical non-autosome names such as X, Y and MT with optional chr prefix. Return a bool. Other numeric or punctuated forms are outside scope.
```

### bits_clear_in_range `csn-python-v2-8b76ed7a5f7fdab43c77df7c3a3a36fc7d09f80b456fa46be8c14cc6e9c85002`

[Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/intervals/operations/__init__.py#L31-L40)

```text
Implement this Python function. Return only Python code.

def bits_clear_in_range(bits, range_start, range_end):

Yield start,end tuples for each span of clear bits in [range_start,range_end)

Clarification: Accept a bit-vector protocol with next_clear(i) and next_set(i) returning positions at or after i, with an end sentinel at least range_end. Yield half-open clear runs clipped to the requested range.
```

### double_check_attribute `csn-python-v2-4a436a3864b676e0e7e0c4ccaf3137d81a18b5587b518bd610c3f9974b2940f0`

[Pinned source](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/ssbio/utils.py#L199-L219)

```text
Implement this Python function. Return only Python code.

def double_check_attribute(object, setter, backup_attribute, custom_error_text=None):

Test truthiness rather than identity with None. A truthy setter succeeds immediately. Otherwise read the named existing attribute and raise ValueError if falsey, using custom text if truthy. Success returns None.
```

### complete_features `csn-python-v2-61b7eedbcdc9702824289a713899ece7f3cc171e32f8e7f85a186908aa682d90`

[Pinned source](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/bcbio/rnaseq/gtf.py#L89-L98)

```text
Implement this Python function. Return only Python code.

def complete_features(db):

iterator returning features which are complete (have a 'gene_id' and a
'transcript_id')

Clarification: Use db.all_features() and feature objects with attributes and featuretype. Yield non-transcript features in order when both attribute keys have a truthy first value. Present attribute values are nonempty sequences.
```

### bezout `csn-python-v2-a2035a908b07e89f0153ef95319090555739176ec3ca5821d031a779ec50d628`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/arithm.py#L19-L29)

```text
Implement this Python function. Return only Python code.

def bezout(a, b):

Bezout coefficients for a and b

:param a,b: non-negative integers
:complexity: O(log a + log b)

Clarification: Return integer coefficients (u, v) such that a*u+b*v=gcd(a,b). For b=0 return (1,0).
```

### max_interval_intersec `csn-python-v2-7f15172c58a45e40399fac5f06aa59c5572170118913c8a8cc23b1f17de9b8e7`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/max_interval_intersec.py#L8-L23)

```text
Implement this Python function. Return only Python code.

def max_interval_intersec(S):

determine a value that is contained in a largest number of given intervals

:param S: list of half open intervals
:complexity: O(n log n), where n = len(S)

Clarification: Require nonempty intervals with left < right, but allow an empty collection. Return (maximum_count, smallest maximizing coordinate), or (0, None) for an empty collection.
```

### write_graph `csn-python-v2-f0696c06b16abe45dcaa97720567d8f43a7c79d88816dd3ea1ce4ed8013a50eb`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/graph.py#L73-L133)

```text
Implement this Python function. Return only Python code.

def write_graph(dotfile, graph, directed=False, node_label=None, arc_label=None, comment='', node_mark=set(), arc_mark=set()):

Use adjacency lists or dictionaries keyed by contiguous vertex indices and optional node and arc labels indexed by vertex and pair. Write to dotfile and return None. The source has no weight argument. Confirm the exact DOT label and mark formatting before approval.
```

### sanitize_dict `csn-python-v2-3bace007b0aad0439882130f49da98e277a5093b94ddb390bf7367c9d769dda8`

[Pinned source](https://github.com/PMEAL/OpenPNM/blob/0547b5724ffedc0a593aae48639d36fe10e0baed/openpnm/utils/misc.py#L267-L280)

```text
Implement this Python function. Return only Python code.

def sanitize_dict(input_dict):

Given a nested dictionary, ensures that all nested dicts are normal
Python dicts.  This is necessary for pickling, or just converting
an 'auto-vivifying' dict to something that acts normal.

Clarification: Copy each mapping-like value with a keys() method into plain dicts recursively. Leave other values, including values inside lists, unchanged. Require acyclic input.
```

### strip_end `csn-python-v2-a6bc69dd7aec078356a70ee7059084d26eb38d60219523146338cc1b402e8c8b`

[Pinned source](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/hwrt/datasets/mfrdb.py#L91-L95)

```text
Implement this Python function. Return only Python code.

def strip_end(text, suffix):

Strip `suffix` from the end of `text` if `text` has that suffix.

Clarification: Remove one matching suffix. Empty or absent suffix leaves the text unchanged. Return a string.
```

### levenshtein `csn-python-v2-74aff7187f43204fbc979cda119a7c377fe48bfd6251ab9c45eec971fcd11587`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/levenshtein.py#L8-L25)

```text
Implement this Python function. Return only Python code.

def levenshtein(x, y):

Levenshtein edit distance

:param x:
:param y: strings
:returns: distance
:complexity: `O(|x|*|y|)`

Clarification: Return the minimum number of unit-cost single-character insertions, deletions and substitutions between the strings. Transposition is outside the operation set.
```

### bitScoreToEValue `csn-python-v2-3e673188abc5227e21bc8316ca62fc30d3a319f9ee11fc82c7a7aba6f44c9eed`

[Pinned source](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/dark/blast/score.py#L24-L42)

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

Clarification: All arguments are numeric scalars. Return (dbSize - dbSequenceCount*lengthAdjustment) * (queryLength - lengthAdjustment) * 2.0**(-bitScore). No database access is needed.
```

### reverse `csn-python-v2-ab27c93029da91c4c9b94eed5f48b1892b1b82f0ca99c12ec5f48c8badf3be5a`

[Pinned source](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/tryalgo/strongly_connected_components.py#L131-L137)

```text
Implement this Python function. Return only Python code.

def reverse(graph):

replace all arcs (u, v) by arcs (v, u) in a graph

Clarification: Use a list of outgoing-neighbor iterables indexed by integer vertex. Return a new adjacency list including isolated vertices, preserving repeated arcs and adding predecessors in source iteration order.
```

### readline `csn-python-v2-78e2e0db7f2da13e92bc0a7d963497e5c41f0aee4deb8ff09a85a9c6cd8e8366`

[Pinned source](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx/align/maf.py#L203-L210)

```text
Implement this Python function. Return only Python code.

def readline(file, skip_blank=False):

Read a line from provided file, skipping any blank or comment lines

Clarification: Accept a text stream with readline(). Always skip lines starting with # in column zero. Skip whitespace-only lines only when skip_blank is true. Return the original line including any newline, or None at EOF.
```

### absolute_abundance `csn-python-v2-52bb47b5c3ff5980fdc79d886a834fa94da9e12dac2d11232f3e522512a47b07`

[Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L45-L65)

```text
Implement this Python function. Return only Python code.

def absolute_abundance(coverage, total_bases):

absolute abundance = (number of bases mapped to genome / total number of bases in sample) * 100

Clarification: Use a nonempty genome mapping with one record per sample and bases at record index zero, positive total_bases and no input key named Unassembled. Return per-genome percentage lists and add an Unassembled list equal to each column's remainder from 100.
```

### calc_custom `csn-python-v2-322fd69af4e3d9a99cf33d5d18e75110f52b0d8ebe4baf47680c457495b64548`

[Pinned source](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/ctbBio/genome_abundance.py#L13-L27)

```text
Implement this Python function. Return only Python code.

def calc_custom(custom, genome, scaffold, sequence, scaffold_coverage, total_bases):

custom = {(reads mapped to scaffold)/(total reads for sample)}/(length of scaffold)

Clarification: Use per-sample coverage numbers, positive corresponding totals, and a nonempty sequence[1]. If the scaffold is absent leave custom unchanged. Otherwise append (coverage*length/total)/length to each genome sample list in custom, creating lists if necessary. Return custom.
```

### str_time_to_day_seconds `csn-python-v2-62dfbadd585d539cc09ee7a14dea32b938caa7b2d5a3e830e03067c9483ea302`

[Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L204-L212)

```text
Implement this Python function. Return only Python code.

def str_time_to_day_seconds(time):

Converts time strings to integer seconds
:param time: %H:%M:%S string
:return: integer seconds

Clarification: Accept three colon-delimited integer fields and return hours*3600 + minutes*60 + seconds. No calendar or time-zone interpretation is needed.
```

### inversion_psf_shape_tag_from_inversion_psf_shape `csn-python-v2-daa31eb4a56d098c545362157ed6a3aa497502ab90d7ef677e4d40974f0c1a6a`

[Pinned source](https://github.com/Jammy2211/PyAutoLens/blob/91e50369c7a9c048c83d217625578b72423cd5a7/autolens/pipeline/tagging.py#L73-L88)

```text
Implement this Python function. Return only Python code.

def inversion_psf_shape_tag_from_inversion_psf_shape(inversion_psf_shape):

Accept None or a two-element shape (height, width). Return an empty string for None, or '_inv_psf_<height>x<width>' otherwise.
```

### parse_defines `csn-python-v2-6257f9697e8a11657aa977d28cceb877646534e92692abd65038610c81e3463e`

[Pinned source](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/sakelib/acts.py#L229-L244)

```text
Implement this Python function. Return only Python code.

def parse_defines(args):

Pass strings with the command-line -D prefix already removed. Split at the first equals sign, default values to the string '1', and let later entries overwrite earlier keys.
```

### list_move_to_front `csn-python-v2-5857dbb4e5330d4bb44108cc24089fb45b0ed20f4eb2c6e783430ca51af83107`

[Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/swhlab/common.py#L125-L131)

```text
Implement this Python function. Return only Python code.

def list_move_to_front(l, value='other'):

if the value is in the list, move it to the front and return it.

Clarification: Copy the input iterable into a list and move only the first equal occurrence to index zero. Keep the order of remaining items. Return the copy.
```

### queen_constraint `csn-python-v2-b7c113c2fb76166ec9c65b5693a052459903edff7e4cf7f19886681b6656e023`

[Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/csp.py#L392-L395)

```text
Implement this Python function. Return only Python code.

def queen_constraint(A, a, B, b):

Constraint is satisfied (true) if A, B are really the same variable,
or if they are not in the same row, down diagonal, or up diagonal.

Clarification: Treat A and B as column indices and a and b as rows. Return True for the same column variable or for different rows on both different diagonals. Return a bool.
```

### forwardSlash `csn-python-v2-c7d790d90fd6901beeb7cb582c7047578cf8f6eb97798e495922670322d8c186`

[Pinned source](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/doc/oldcode/swhlab/core/common.py#L625-L629)

```text
Implement this Python function. Return only Python code.

def forwardSlash(listOfFiles):

Modify the list of path strings in place by replacing backslashes with forward slashes, preserving case. Return the same list.
```

### class_name `csn-python-v2-41fc9d98d025cbd068ea44afd2c05b488fffe8875605f9c355de2716250fdddc`

[Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/util/class_name.py#L1-L9)

```text
Implement this Python function. Return only Python code.

def class_name(c):

:param c: either an object or a class
:return: the classname as a string

Clarification: Accept a class or an instance and return its class's __module__ plus a dot plus __name__. Nested class names use __name__, without enclosing class names.
```

### fill `csn-python-v2-a510194ab6ad2507ace3269012755b3c464f6b1496bea4207977a2c2cb88f89d`

[Pinned source](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/bibliopixel/layout/geometry/strip.py#L22-L30)

```text
Implement this Python function. Return only Python code.

def fill(strip, item, start=0, stop=None, step=1):

Fill a portion of a strip from start to stop by step with a given item.
If stop is not given, it defaults to the length of the strip.

Clarification: Accept a mutable indexable sequence. Assign item at indices from range(start, len(strip) if stop is None else stop, step). Require valid indices and nonzero step. Return None.
```

### execute `csn-python-v2-04f902cfbf377c2a8f2a02a5eaa2610b5915980caea8b2bbd5e34131eee14322`

[Pinned source](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/gtfspy/util.py#L176-L189)

```text
Implement this Python function. Return only Python code.

def execute(cur, *args):

Utility function to print sqlite queries before executing.

Use instead of cur.execute().  First argument is cursor.

cur.execute(stmt)
becomes
util.execute(cur, stmt)

Clarification: Use a cursor-like object with execute. Scope debug output to examples with one placeholder per argument, no question marks in quoted text, and a tuple of parameters. Forward the original arguments and return the cursor result.
```

### memoize `csn-python-v2-4af78201885b09771c3eb5658b66d0a75c4b9b0bfa1de8d2982dcb2191f765df`

[Pinned source](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/aima/utils.py#L606-L624)

```text
Implement this Python function. Return only Python code.

def memoize(fn, slot=None):

Memoize fn: make it remember the computed value for any argument list.
If slot is specified, store result in that slot of first argument.
If slot is false, store results in a dictionary.

Clarification: Use Python 3 dictionary membership. Without a truthy slot, cache by a hashable positional-argument tuple. With a slot, cache once per first object via its attribute, regardless of other arguments. No keyword arguments are in scope.
```

### load_config_vars `csn-python-v2-96e8907e71048aa17cf77c12dbd3ef9c0d7e30089b14c3a442f978deb459079b`

[Pinned source](https://github.com/Shapeways/coyote_framework/blob/cb29899b984a21d56bf65d0b1d907073948fe16c/coyote_framework/config/abstract_config.py#L100-L116)

```text
Implement this Python function. Return only Python code.

def load_config_vars(target_config, source_config):

Read public attributes from dir(source_config), including inherited ones, and assign non-None values on target_config. Do not copy private attributes. Return None.
```

### set_cors_config `csn-python-v2-1db90ed9f9b876e6e71dd2576ea09fb6a0dc9d4eecaeabc2f37efdc0e2e3d092`

[Pinned source](https://github.com/mardix/Mocha/blob/bce481cb31a0972061dd99bc548701411dcb9de3/mocha/ext.py#L294-L306)

```text
Implement this Python function. Return only Python code.

def set_cors_config(app):

Flask-Cors (3.x.x) extension set the config as CORS_*,
 But we'll hold the config in CORS key.
 This function will convert them to CORS_* values
:param app:
:return:

Clarification: Accept an object with mutable .config. If CORS is present, uppercase its mapping keys and add them with prefix CORS_, retaining any explicit prefixed values. Return None.
```

### get_volumes_from `csn-python-v2-32995f1874437f4562518e144c67af8bad26597138e6a2d4988936fdeb13e830`

[Pinned source](https://github.com/merll/docker-map/blob/e14fe86a6ff5c33d121eb2f9157e9359cb80dd02/dockermap/map/runner/utils.py#L112-L167)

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

Clarification: Specify the lightweight protocols: container_map.name and use_attached_parent_name, policy.aname, cname and default_volume_paths, config.uses entries with name and readonly, and config.attaches entries with name. Clarify precedence for each of the three include/parent branches before accepting.
```

### norm_shape `csn-python-v2-a91bdf0466f1abf9333764eee6f617c072b9f2fa9ba877b48b1b97d4cd7e88c0`

[Pinned source](https://github.com/dshean/pygeotools/blob/5ac745717c0098d01eb293ff1fe32fd7358c76ab/pygeotools/lib/malib.py#L1954-L1979)

```text
Implement this Python function. Return only Python code.

def norm_shape(shape):

Normalize numpy array shapes so they're always expressed as a tuple,
even for one-dimensional shapes.

Parameters
    shape - an int, or a tuple of ints

Returns
    a shape tuple

Clarification: Accept values coercible by int() or iterable inputs. Return (int(shape),) when scalar coercion succeeds; otherwise return tuple(shape). Convert TypeError in both attempts to TypeError for invalid shape. Scalar ValueError propagates.
```

### fix_jp2_image `csn-python-v2-9424cd53b1d9a854db7c387e71de7e34ffd8a403d0fbf12bc1c500f053ad20bb`

[Pinned source](https://github.com/sentinel-hub/sentinelhub-py/blob/08a83b7f1e289187159a643336995d8369860fea/sentinelhub/io_utils.py#L344-L365)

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

Clarification: Accept an image-like object supporting right shift at depth 15. Return the same object at 8 or 16, and image >> 1 at 15. Translate shift TypeError to IOError. Other depths raise ValueError. No Pillow or OpenCV import is required.
```

### get_gene_seqs `csn-python-v2-7b4b8bce25165696c407eed4c4331a581171a15ad55082a92fc95e6cee4c2a26`

[Pinned source](https://github.com/OLC-Bioinformatics/sipprverse/blob/d4f10cdf8e1a39dac0953db61c21c97efc6006de/pointfinder/PointFinder.py#L10-L23)

```text
Implement this Python function. Return only Python code.

def get_gene_seqs(database_path, gene):

This function takes the database path and a gene name as inputs and 
returns the gene sequence contained in the file given by the gene name

Clarification: Treat database_path as a directory path and gene as a filename stem. From <gene>.fsa skip the first line and concatenate the stripped remaining lines. Return a string and propagate file errors.
```

### refetch_for_update `csn-python-v2-22a29379af202427ba8cbe2608bc2b5be1c5b9950d65366e748ddccc0f09d3f3`

[Pinned source](https://github.com/cltrudeau/django-awl/blob/70d469ef9a161c1170b53aa017cf02d7c15eb90c/awl/utils.py#L46-L56)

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

Clarification: Accept a saved object with id and a class-level objects manager. Call select_for_update().get(id=obj.id) and return the fetched object. Require the caller to provide an active transaction when the backend requires one.
```

