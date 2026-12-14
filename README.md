# profiles-pycorelib

A Python Native package that registers the core python models

## Releases

### Stable releases

Squash merge changes to `main` using Conventional Commit titles. release-please opens or updates a `chore: release X.Y.Z` PR with the changelog, manifest and `version.py` bump. Review the version, then squash merge the release PR to create the tag and GitHub release.

Pycorelib uses the same major and minor as the WHT line it supports and maintains its own patch versions. The wheel depends on `profiles-rudderstack==<major>.<minor>.*` based on the package version. Changes on `main` advance the patch by default, including features and breaking changes. To move to a new WHT line, choose an unused, higher stable version. End the squash commit message of a release-worthy PR with a blank line followed by a `Release-As: 0.27.0` footer (substitute the chosen version, omitting the `v`). Check the generated release PR's version before approving it and keep its original title.

The release workflow builds the wheel from the `vX.Y.Z` tag and attaches the wheel and `profiles_pycorelib_dist_vX.Y.Z.tar.gz` to the GitHub release. It publishes the same wheel to the internal index first and then to PyPI. After both uploads succeed, it dispatches the tag to `rudder-sources` to update the downstream pin. GitHub creates the release before the wheel build. If any later job fails, select **Re-run failed jobs** in the original run to continue with the existing tag.

### WHT prereleases and non-production publishing

Cut a `release-candidate/<version>` branch from `main` for the intended WHT line, for example `release-candidate/0.27`, `release-candidate/0.27.0` or `release-candidate/0.27.0-rc.1`. Squash merge a release-worthy PR into that branch with the exact WHT version as a `Release-As: 0.27.0-rc.1` footer. Subsequent fixes on that branch increment the RC number by default. If a breaking change leads release-please to propose a different line, squash merge a follow-up with an explicit `Release-As` on the intended line before approving the release PR. If an invalid release PR has already merged, remove its `autorelease: pending` label after confirming no tag was created, revert the version bump, and add the correct footer on a follow-up PR.

Merging a valid release PR on the candidate branch creates a GitHub prerelease with its wheel and archive. Use a separate stable release PR on `main` when the WHT line is ready for production.

In Actions, run **Publish to a non-production package index** from `main`, entering a GitHub release tag and choosing `pypi-dev-rudder` or `pypi-test`. Both use the wheel attached to the release.

### Release setup

- Before merging the release migration, restrict the `pypi-prod` deployment branch policy to `main` and protect `v*` tags against updates and deletion. Before the first automated release, also restrict tag creation to the release App. The PyPI trusted publisher uses repository `rudderlabs/profiles-pycorelib`, workflow `publish.yaml` and environment `pypi-prod`.
- Require `check-candidate-version` on candidate branches to catch a version on the wrong WHT line before merge. The workflow also checks the version before tagging.
- The release App needs access to `profiles-pycorelib` and `rudder-sources` through `RELEASE_APP_CLIENT_ID` and `RELEASE_PRIVATE_KEY`. Land the receiver update before the first automated stable release so the dispatch opens a PR updating the pins in `requirements.txt` and `Makefile`. [Receiver update](https://github.com/rudderlabs/rudder-sources/pull/3795)
- The internal index uses the existing `USER` and `PASSWORD` secrets in `pypi-dev-rudder`. Both automated stable uploads and manual promotions run from `refs/heads/main`, including manual promotion of a release candidate. If the environment restricts deployment branches, allow `main`.
- TestPyPI needs its own trusted publisher for `publish-nonproduction.yaml` and `pypi-test` before its first manual upload.
- After the first successful stable release, remove `last-release-sha` from both configs in a `ci:` PR. It marks the main commit used to build the legacy `v0.26.1` release, whose version-only tag commit sits outside main history.

## Models

- Common Col Union

- PyPlot

## Usage Examples:

### - CommonColumnUnionModel

#### Here's an example of how a CommonColumnUnionModel can be defined in a YAML configuration file:

```yaml
- name: test_common_column_union
  model_type: common_column_union
  model_spec:
    inputs:
      - inputs/tbl_a
      - inputs/tbl_b
      - inputs/tbl_c
```

### - PyPlotModel

#### Here's an example of how a PyPlotModel can be defined in a YAML configuration file:

```yaml
- name: total_ids_vs_credits_spent
  model_type: pyplot
  model_spec:
    materialization:
      output_type: image
      run_type: discrete
    title: Total IDs vs. Credits Spent
    size: 8x8 # Optional with Defaults
    grid: true # Optional with Defaults
    extension: .png
    x_axis:
      label: Total IDs (in thousands)
      column: total_ids
      inputs:
        - models/input_table_size
        - models/input_table_size_2
      transformation: x / 1000
    y_axis:
      label: Credits Spent
      column: run_time_in_sec
      inputs:
        - models/id_stitcher_runtime
        - models/id_stitcher_runtime_2
      transformation: y / 3600
```

- Attribution Model

A sample yaml that uses this is as follows:
```
  - name: attribution_scores_revenue
    model_type: campaign_attribution_scores
    model_spec:
      touchpoint_var: campaigns_list
      days_since_first_seen_var: days_since_first_seen
      first_seen_since: 90
      conversion_entity_var: gross_amt_spent_overall
      entity: user      
```

This yaml would be part of a standard profiles project with following mandatory entity vars:
1. `campaigns_list`: This has to be of array type, with structure similar to [campaign1, page1, event2, campaign2 etc..]. It can have duplicates, and the model treats each independently. It does not deduplicate the list. The order of the list is important, as the model treats the first element as the first touchpoint, and the last element as the conversion touchpoint.
2. `days_since_first_seen_var`: This is the number of days since the user was first seen. It is a numeric field. It is used to filter out touchpoints that are older than the specified number of days. So the output of this model would include campaign performance only for the users seen since the last N days, where N is the value of `first_seen_since` parameter.
3. `conversion_entity_var`: This is the entity that is being measured. It is a numeric/boolean field. It is used to calculate the attribution scores. For example, to attribute revenue to different campaign sources, this would be something like amount_spent_overall. To attribute conversions to different campaign sources, this would be a boolean entity var such as is_converted, is_payer, has_signed_up etc. The boolean column can have values as True/False, or 1/0. Both are handled. 1 is treated as True and 0 as False. WARNING: If this is a numeric column, markov model treats it as boolean only, with anything > 0 is counted as a conversion. This is a temporary limitation and will be fixed in future

Limitations in V0:
1. Not calculating shapley values. Only - first touch, last touch, linear, and markov. We can also include other models such as time decay, position based etc.
2. Has strict assumptions on the datatypes- mainly touch points - we should probably support comma separated string types too and convert that as arraytype in this model
3. The data gets loaded in memory. So, if the data is too large, it might crash on UI. This is typically not a problem for local runs. 