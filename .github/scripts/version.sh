#!/usr/bin/env bash
# Version rules of the release workflows: bash .github/scripts/version.sh COMMAND
#   stable             release.yml: drop the pre-release suffix and check the tag
#   sync-develop       release.yml: merge main into develop and start the next beta
#   beta               beta-release.yml: pick a beta number that is not released yet
#   alpha              alpha-release.yml: name the alpha of a side branch
#   pull-request       pull-request-develop.yml: bump the version and check it
#   differs-from-main  pull-request-build.yml: the version must change
#
# The job conditions of release.yml and beta-release.yml match the messages of the
# version commits made here.
set -eo pipefail

# project.version of the pyproject.toml given on stdin.
read_version() {
  python -c 'import sys, tomllib; print(tomllib.load(sys.stdin.buffer)["project"]["version"])'
}

# Release part of a version without its pre-release suffix, as sortable text.
release_key() {
  local release="${1%%[a-zA-Z]*}" major minor patch
  IFS=. read -r major minor patch <<< "$release"
  printf '%05d%05d%05d' "$major" "$minor" "$patch"
}

# The release component a branch raises, from its Conventional Branch type.
branch_level() {
  case "$1" in
    feature/* | feat/*) echo minor ;;
    *) echo patch ;;
  esac
}

# The release that branch $1 leads to from the stable version $2.
branch_target() {
  local major minor patch
  IFS=. read -r major minor patch <<< "${2%%[a-zA-Z]*}"
  case "$(branch_level "$1")" in
    minor) echo "${major}.$((minor + 1)).0" ;;
    patch) echo "${major}.${minor}.$((patch + 1))" ;;
  esac
}

# --bump stable only succeeds when the version is a pre-release.
is_prerelease() {
  uv version --bump stable --dry-run --short >/dev/null 2>&1
}

output() {
  echo "$1=$2" >> "$GITHUB_OUTPUT"
}

set_identity() {
  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
}

commit_version() {
  set_identity
  git add pyproject.toml uv.lock
  git commit -m "$1"
}

# The commit is pushed to main by the workflow, after every check has passed.
stable() {
  local changed=false sha version tag existing commit

  if is_prerelease; then
    uv version --bump stable --no-sync
    commit_version "chore: set stable version $(uv version --short --frozen)"
    changed=true
  fi
  sha="$(git rev-parse HEAD)"
  version="$(uv version --short --no-sync)"
  tag="v${version}"

  # A tag on this same commit is left by an earlier attempt and is reused.
  git fetch --force --tags origin
  for existing in $(git tag --list "$tag" "${tag}-*" "${tag}+*"); do
    commit="$(git rev-list -n 1 "$existing")"
    if [[ "$commit" != "$sha" ]]; then
      echo "::error::${existing} already points to ${commit}; bump project.version before releasing another commit."
      exit 1
    fi
  done

  output changed "$changed"
  output sha "$sha"
  output version "$version"
  output tag "$tag"
}

# main gets the stable version commit that develop lacks. It is merged back, and
# develop then starts the next beta cycle.
sync_develop() {
  local attempt develop_version main_version
  set_identity

  # beta-release.yml also pushes to develop. After a rejected push, the merge
  # and the version are worked out again from the newest develop.
  for attempt in 1 2 3 4 5; do
    git fetch --no-tags origin main develop
    git reset --hard origin/develop
    develop_version="$(uv version --short --no-sync)"
    main_version="$(git show origin/main:pyproject.toml | read_version)"

    if ! git merge-base --is-ancestor origin/main HEAD; then
      # When both branches moved, both may have changed the version line.
      # Giving develop main's version first lets that line merge cleanly.
      if ! git merge-base --is-ancestor HEAD origin/main \
        && [[ "$develop_version" != "$main_version" ]]; then
        uv version "$main_version" --no-sync
        git commit -m "chore: align version with main" -- pyproject.toml uv.lock
      fi
      if ! git merge --no-edit -m "chore: merge main into develop" origin/main; then
        git merge --abort
        echo "::error::Merging main into develop conflicts. Merge main into develop by hand."
        exit 1
      fi
    fi

    # A beta already ahead of main stays. Otherwise the next cycle starts.
    if [[ "$(release_key "$develop_version")" > "$(release_key "$main_version")" ]]; then
      uv version "$develop_version" --no-sync
    else
      uv version --bump patch --bump beta --no-sync
    fi
    git add pyproject.toml uv.lock
    if ! git diff --cached --quiet; then
      git commit -m "chore: start beta version $(uv version --short --frozen)"
    fi

    if git push origin HEAD:develop; then
      return
    fi
    echo "::warning::Push to develop failed (attempt ${attempt} of 5)."
    sleep "$((attempt * 5))"
  done
  echo "::error::Could not push to develop. Re-run this job."
  exit 1
}

# Pull requests normally arrive with a new beta version. A direct push or a
# Dependabot pull request does not, and two pull requests can arrive with the
# same one, so it is raised here.
beta() {
  local changed=false tag
  git fetch --force --tags origin

  if ! is_prerelease; then
    uv version --bump patch --bump beta --no-sync
    changed=true
  fi
  while tag="v$(uv version --short --frozen)" \
    && git show-ref --verify --quiet "refs/tags/${tag}" \
    && [[ "$(git rev-list -n 1 "$tag")" != "$(git rev-parse HEAD)" ]]; do
    uv version --bump beta --no-sync
    changed=true
  done

  if [[ "$changed" == true ]]; then
    commit_version "chore: bump beta version $(uv version --short --frozen)"
  fi
  output changed "$changed"
  output version "$(uv version --short --frozen)"
  output sha "$(git rev-parse HEAD)"
}

# The alpha belongs to the release this branch is heading for, worked out as on
# pull requests to develop, unless develop already has an open pre-release that is
# as high. The run number makes each push unique: 1.3.0a57 sorts before the
# 1.3.0b1 that follows on develop and 1.3.0 on main.
# Needs BRANCH and GITHUB_RUN_NUMBER.
alpha() {
  local main_version develop_version release version
  git fetch --no-tags origin main develop
  main_version="$(git show origin/main:pyproject.toml | read_version)"
  develop_version="$(git show origin/develop:pyproject.toml | read_version)"

  release="$(branch_target "$BRANCH" "$main_version")"
  if [[ "$develop_version" == *[a-zA-Z]* ]] \
    && [[ ! "$(release_key "$develop_version")" < "$(release_key "$release")" ]]; then
    release="${develop_version%%[a-zA-Z]*}"
  fi

  version="${release}a${GITHUB_RUN_NUMBER}"
  uv version "$version" --no-sync
  output version "$version"
}

# A major release is not a branch type: bump it by hand with
# 'uv version --major ...' and it is kept. A pre-release of an equal or higher
# level is already open, so then only the pre-release number moves:
# 1.2.1b1 -> 1.2.1b2. Otherwise the level is raised as well:
# 1.2.0 -> 1.2.1b1, 1.2.1b2 -> 1.3.0b1, 1.3.0b2 -> 2.0.0b1.
# Needs HEAD_REPO, HEAD_REF, GITHUB_SERVER_URL and GITHUB_REPOSITORY.
pull_request() {
  local develop_version main_version current_version target pr_version

  # Not origin: on a pull request from a fork, origin is the fork.
  git fetch --no-tags "${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}" \
    "+refs/heads/main:refs/remotes/base/main" \
    "+refs/heads/develop:refs/remotes/base/develop"
  develop_version="$(git show base/develop:pyproject.toml | read_version)"
  main_version="$(git show base/main:pyproject.toml | read_version)"
  current_version="$(uv version --short --frozen)"

  if [[ "$current_version" == "$develop_version" ]]; then
    if [[ "$HEAD_REPO" != "$GITHUB_REPOSITORY" ]]; then
      echo "::notice::Pull requests from forks cannot be bumped automatically."
    else
      target="$(branch_target "$HEAD_REF" "$main_version")"
      if is_prerelease \
        && [[ ! "$(release_key "$current_version")" < "$(release_key "$target")" ]]; then
        uv version --bump beta --no-sync
      else
        uv version --bump "$(branch_level "$HEAD_REF")" --bump beta --no-sync
      fi
      commit_version "chore: bump pre-release version"
      git push origin "HEAD:${HEAD_REF}"
    fi
  fi

  pr_version="$(uv version --short --frozen)"
  if ! is_prerelease; then
    echo "::error::Project version ${pr_version} is not a pre-release. Run 'uv version --bump patch --bump beta'."
    exit 1
  fi
  if [[ "$pr_version" == "$develop_version" ]]; then
    echo "::error::Project version ${pr_version} matches develop. Run 'uv version --bump beta'."
    exit 1
  fi
  if [[ ! "$(release_key "$pr_version")" > "$(release_key "$main_version")" ]]; then
    echo "::error::Project version ${pr_version} is not newer than main (${main_version}). Merge main into this branch."
    exit 1
  fi
}

differs_from_main() {
  local main_version pr_version
  git fetch --no-tags origin main
  main_version="$(git show FETCH_HEAD:pyproject.toml | read_version)"
  pr_version="$(uv version --short --no-sync)"
  if [[ "$pr_version" == "$main_version" ]]; then
    echo "::error::Project version ${pr_version} matches main. Bump project.version in pyproject.toml."
    exit 1
  fi
}

main() {
  case "$1" in
    stable) stable ;;
    sync-develop) sync_develop ;;
    beta) beta ;;
    alpha) alpha ;;
    pull-request) pull_request ;;
    differs-from-main) differs_from_main ;;
    *)
      echo "Unknown command: $1" >&2
      exit 2
      ;;
  esac
}

# One line, so bash has read the whole file before sync-develop rewrites it.
main "$@"; exit
