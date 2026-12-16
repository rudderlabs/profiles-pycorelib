#!/usr/bin/env bash
set -euo pipefail

branch=$1
version=$(jq -er '.["."] | strings' .release-please-manifest.json)
number='(0|[1-9][0-9]*)'
stable="${number}\.${number}\.${number}"
prerelease="${stable}-(alpha|beta|rc)\.${number}"
candidate_branch="^release-candidate/(${number}\.${number})(\.${number}(-(alpha|beta|rc)\.${number})?)?$"

if [[ "$branch" == main && "$version" =~ ^${stable}$ ]]; then
  echo "skip_release=false"
elif [[ "$branch" =~ $candidate_branch ]]; then
  wht_line=${BASH_REMATCH[1]}
  if [[ "$version" =~ ^${stable}$ ]]; then
    # A new candidate branch inherits the stable version from main.
    echo "skip_release=true"
  elif [[ "$version" =~ ^${prerelease}$ && "$version" == "${wht_line}."* ]]; then
    echo "skip_release=false"
  else
    echo "Candidate version $version must be a prerelease on WHT $wht_line. Set a matching Release-As footer." >&2
    exit 1
  fi
else
  echo "Version $version is invalid for $branch. Use a stable version on main or name the candidate branch for its WHT version." >&2
  exit 1
fi
