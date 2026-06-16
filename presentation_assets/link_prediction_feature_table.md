# Link Prediction Feature Table

Final plain LightGBM LambdaRank model: **92 pair-level features**.

`u` is the source user and `v` is the candidate account.

| Feature family | Count | Features |
|---|---:|---|
| Graph topology | 23 | `reverse_follow_visible`, `paths_uv`, `paths_vu`, `length3_uv`, `length3_vu`, `common_successors`, `common_predecessors`, `common_undirected_neighbors`, `adamic_adar_undirected`, `resource_allocation_undirected`, `adamic_adar_out_in`, `resource_allocation_out_in`, `jaccard_successors`, `jaccard_predecessors`, `jaccard_undirected`, `jaccard_out_in`, `path_strength_out_in`, `path_share_of_source_out`, `path_share_of_target_in`, `salton_undirected`, `sorensen_undirected`, `hpi_undirected`, `hdi_undirected` |
| Temporal recency | 18 | `recent_paths_uv`, `recent_target_paths_uv`, `recent_recent_paths_uv`, `recent_path_strength_out_in`, `recent_path_share_of_source_out`, `recent_path_share_of_target_in`, `recent_out_7_u`, `recent_in_7_v`, `recent_out_30_u`, `recent_in_30_v`, `log_recent_out_7_u`, `log_recent_in_7_v`, `log_recent_out_30_u`, `log_recent_in_30_v`, `last_out_days_u`, `last_in_days_v`, `log1p_last_out_days_u`, `log1p_last_in_days_v` |
| Degree and scale | 16 | `out_deg_u`, `in_deg_u`, `out_deg_v`, `in_deg_v`, `und_deg_u`, `und_deg_v`, `log_out_deg_u`, `log_in_deg_v`, `out_u_x_in_v`, `log_out_u_x_in_v`, `und_u_x_und_v`, `log_und_u_x_und_v`, `out_u_plus_in_v`, `abs_out_u_minus_in_v`, `out_u_to_in_v_ratio`, `in_v_to_out_u_ratio` |
| Feed and interest overlap | 8 | `shared_feeds`, `jaccard_feeds`, `feed_containment_u`, `feed_containment_v`, `feeds_u`, `feeds_v`, `shared_feed_like_sum`, `shared_feed_like_max` |
| Profile activity metadata | 12 | `u_followers`, `u_follows`, `u_posts`, `v_followers`, `v_follows`, `v_posts`, `log_u_followers`, `log_v_followers`, `log_u_follows`, `log_v_follows`, `log_u_posts`, `log_v_posts` |
| SVD embedding similarity | 15 | `svd_directed_dot`, `svd_directed_cosine`, `svd_directed_l2`, `svd_directed_reverse_dot`, `svd_directed_reverse_cosine`, `svd_undirected_dot`, `svd_undirected_cosine`, `svd_undirected_l2`, `svd_undirected_reverse_dot`, `svd_undirected_reverse_cosine`, `svd_transition_dot`, `svd_transition_cosine`, `svd_transition_l2`, `svd_transition_reverse_dot`, `svd_transition_reverse_cosine` |

Important interpretation: these are all computed from the historical graph and metadata before the prediction window, so the model ranks future follows without seeing the future edges.

