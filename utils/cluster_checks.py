import pandas as pd


def check_misgrouped_items(predicted_groups, true_groups, verbose=False):
    """
    For each predicted group, assign the true structure label with which it
    has the greatest overlap (most shared items). Then print any items whose
    own true structure doesn't match the label assigned to their predicted
    group.
 
    Parameters
    ----------
    predicted_groups  : pd.DataFrame with columns [structure, perf_id]  (predicted cluster)
    true_groups       : pd.DataFrame with columns [composer, composition_id, perf_id, structure, structure_correct]  (true structure)


    Returns
    -------
    results : pd.DataFrame
        Merged table containing each performance's predicted group and true group, 
        along with the assigned true structure label for its predicted structure label.
        Misgrouped performances and fragmented clusters are reported based on this table

    """
    pred = predicted_groups.rename(columns={"structure": "pred_cluster"})
    true = true_groups[["perf_id", "structure_correct"]].rename(columns={"structure_correct": "true_structure"})
 
    # assign sequential group numbers to unique true structures
    unique_true = sorted(true["true_structure"].unique())
    true_group_id = {structure: f"true_group_{i+1}" for i, structure in enumerate(unique_true)}
    true["true_group_id"] = true["true_structure"].map(true_group_id)
 
    results = pred.merge(true, on="perf_id", how="left")
 
    # contingency table: rows = predicted clusters, cols = true structures, values = overlap counts
    # overlap = pd.crosstab(results["true_structure"], results["pred_cluster"])
    overlap = pd.crosstab(results["pred_cluster"], results["true_structure"])
    if verbose: print(overlap)
    # (predicted_group, true_structure)
    # ideal clusters: 1 value across rows in one column
    # fragmented clusters: n values across rows in one column
    # wrong clusters: n values across columns in one row
    
    # assign each predicted cluster to the true structure it overlaps with most
    assigned_label = overlap.idxmax(axis=1)
    if verbose:
        print("Assigned true structure per predicted group:")
        for label, cluster in assigned_label.items():
            print(f"  {label} -> {cluster}")
        print()

    # check items whose true structure != assigned label of their predicted cluster -> wrong clusters
    results["assigned_structure"] = results["pred_cluster"].map(assigned_label)
    if verbose: print(results)

    misgrouped = results[results["true_structure"] != results["assigned_structure"]]
 
    if misgrouped.empty:
        print("No misgrouped items.")
    else:
        print("Misgrouped items:")
        for _, row in misgrouped.iterrows():
            print(f"  perf_id {row['perf_id']}: predicted {row['pred_cluster']} "
                  f"(assigned '{row['assigned_structure']}') "
                  f"but true group is {row['true_group_id']} ('{row['true_structure']}')")
        print()

    # check groups that were incorrectly fragmented (predicted n groups for items belonging to same group)
    predicted_per_true = results.groupby("true_structure")["pred_cluster"].nunique()
    fragmented = predicted_per_true[predicted_per_true > 1]

    if fragmented.empty:
        print("No fragmented true groups.")
    else:
        print("Fragmented true groups:")
        for structure, n_clusters in fragmented.items():
            clusters = sorted(
                results.loc[
                    results["true_structure"] == structure, "pred_cluster"
                ].unique()
            )
            print(f"  {structure}: split across {n_clusters} predicted clusters {clusters}")
            print(results[results['pred_cluster'].isin(clusters)])
    print()

    return results