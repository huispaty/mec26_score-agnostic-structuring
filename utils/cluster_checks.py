import pandas as pd


def prepare_group_assignments(predicted_groups, true_groups):
    """
    Merge predicted and true group assignments by performance ID.

    Parameters
    ----------
    predicted_groups : pd.DataFrame
        DataFrame with columns [structure, perf_id], where `structure`
        contains the predicted cluster.
    true_groups : pd.DataFrame
        DataFrame with columns [composer, composition_id, perf_id,
        structure, structure_correct], where `structure_correct` contains
        the true structure.

    Returns
    -------
    pd.DataFrame
        Table containing the predicted cluster, true structure, and true
        group ID for each performance.
    """
    pred = predicted_groups[["perf_id", "structure"]].rename(
        columns={"structure": "pred_cluster"}
    )

    true = true_groups[["perf_id", "structure_correct"]].rename(
        columns={"structure_correct": "true_structure"}
    )

    # Assign sequential IDs to unique true structures
    unique_true = sorted(true["true_structure"].dropna().unique())
    true_group_id = {
        structure: f"true_group_{i + 1}"
        for i, structure in enumerate(unique_true)
    }
    true["true_group_id"] = true["true_structure"].map(true_group_id)

    return pred.merge(true, on="perf_id", how="left")


def check_misgrouped_items(results, verbose=False):
    """
    Check whether predicted clusters contain items from different true groups.

    Each predicted cluster is assigned the true structure with which it has
    the greatest overlap. Items whose true structure differs from this
    assigned structure are reported as misgrouped.

    Parameters
    ----------
    results : pd.DataFrame
        Output of `compare_group_assignments`.
    verbose : bool
        If True, print the contingency table and assigned structures.

    Returns
    -------
    pd.DataFrame
        Rows corresponding to misgrouped items.
    """
    overlap = pd.crosstab(
        results["pred_cluster"],
        results["true_structure"],
    )
    # (predicted_group, true_structure)
        # ideal clusters: 1 value across rows in one column
        # fragmented clusters: n values across rows in one column
        # wrong clusters: n values across columns in one row

    if verbose:
        print("Overlap:")
        print(overlap)
        print()

    # Assign each predicted cluster to its dominant true structure
    assigned_label = overlap.idxmax(axis=1)

    if verbose:
        print("Assigned true structure per predicted group:")
        for cluster, structure in assigned_label.items():
            print(f"  {cluster} -> {structure}")
        print()

    results = results.copy()
    results["assigned_structure"] = results["pred_cluster"].map(assigned_label)

    misgrouped = results[
        results["true_structure"] != results["assigned_structure"]
    ]

    if verbose:
        if misgrouped.empty:
            print("No misgrouped items.")
        else:
            print("Misgrouped items:")
            for _, row in misgrouped.iterrows():
                print(
                    f"  perf_id {row['perf_id']}: "
                    f"predicted {row['pred_cluster']} "
                    f"(assigned '{row['assigned_structure']}') "
                    f"but true group is {row['true_group_id']} "
                    f"('{row['true_structure']}')"
                )
            print()

    return misgrouped


def check_fragment_clusters(results, verbose=False):
    """
    Check whether true structures have been split across multiple predicted
    clusters.

    Parameters
    ----------
    results : pd.DataFrame
        Output of `compare_group_assignments`.
    verbose : bool
        If True, print fragmented groups and their predicted clusters.

    Returns
    -------
    dict
        Mapping from each fragmented true structure to the predicted clusters
        into which it was split.
    """
    predicted_per_true = (
        results.groupby("true_structure")["pred_cluster"]
        .nunique()
    )

    fragmented = predicted_per_true[predicted_per_true > 1]

    fragmented_groups = {}

    for structure, n_clusters in fragmented.items():
        clusters = sorted(
            results.loc[
                results["true_structure"] == structure,
                "pred_cluster",
            ].unique()
        )

        fragmented_groups[structure] = clusters

        if verbose:
            print(
                f"  {structure}: split across "
                f"{n_clusters} predicted clusters {clusters}"
            )
            print(
                results[results["pred_cluster"].isin(clusters)]
            )
            return

    if verbose:
        if fragmented.empty:
            print("No fragmented true groups.")
        print()

    return fragmented_groups

