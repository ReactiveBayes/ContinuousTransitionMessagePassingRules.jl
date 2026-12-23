# Release a new version: `julia scripts/bump.jl <major|minor|patch|X.Y.Z> [root]`, or `make bump`.
#
# The version is recorded in two files, and both are rewritten:
#   - Project.toml: the `version` field;
#   - CHANGELOG.md: what stands under `## [Unreleased]` becomes the section of the new version,
#     dated today, under an `[Unreleased]` left empty, and the links at the foot follow.
# Nothing is committed and no tag is made: TagBot tags the release once it is registered.

using Dates: today

const REPOSITORY = "https://github.com/ReactiveBayes/ContinuousTransitionMessagePassingRules.jl"

fail(message) = (println(stderr, "bump: ", message); exit(1))

function next_version(current::VersionNumber, request::AbstractString)
    request == "major" && return VersionNumber(current.major + 1, 0, 0)
    request == "minor" && return VersionNumber(current.major, current.minor + 1, 0)
    request == "patch" && return VersionNumber(current.major, current.minor, current.patch + 1)
    occursin(r"^\d+\.\d+\.\d+$", request) || fail("expected major, minor, patch or a version X.Y.Z, got \"$request\"")
    return VersionNumber(request)
end

function bump(request::AbstractString, root::AbstractString)
    project_path, changelog_path = joinpath(root, "Project.toml"), joinpath(root, "CHANGELOG.md")
    project, changelog = read(project_path, String), read(changelog_path, String)

    field = match(r"^version = \"([^\"]+)\"$"m, project)
    field === nothing && fail("no version field in $project_path")
    current = VersionNumber(field[1])
    new = next_version(current, request)
    new > current || fail("$new is not above the current version $current")
    occursin("## [$new]", changelog) && fail("the changelog already has a section for $new")

    heading = findfirst("## [Unreleased]\n", changelog)
    heading === nothing && fail("no `## [Unreleased]` section in $changelog_path")
    following = findnext(r"^## \["m, changelog, last(heading) + 1)
    following === nothing && fail("no released section after `## [Unreleased]` in $changelog_path")
    notes = strip(changelog[(last(heading) + 1):(first(following) - 1)])
    isempty(notes) && fail("nothing under `## [Unreleased]`: describe the release there first")

    link = Regex("^\\[Unreleased\\]: " * REPOSITORY * "/compare/v[^.]+\\.[^.]+\\.[^.]+\\.\\.\\.HEAD\$", "m")
    occursin(link, changelog) || fail("no `[Unreleased]: …/compare/vX.Y.Z...HEAD` link at the foot of $changelog_path")

    changelog = string(
        changelog[1:last(heading)], "\n## [$new] - $(today())\n\n", notes, "\n\n", changelog[first(following):end],
    )
    changelog = replace(
        changelog,
        link => "[Unreleased]: $REPOSITORY/compare/v$new...HEAD\n[$new]: $REPOSITORY/compare/v$current...v$new",
    )
    project = replace(project, field.match => "version = \"$new\""; count = 1)

    write(project_path, project)
    write(changelog_path, changelog)
    println("$current → $new: Project.toml and CHANGELOG.md rewritten, nothing committed.")
    return new
end

if abspath(PROGRAM_FILE) == @__FILE__
    1 <= length(ARGS) <= 2 || fail("usage: julia scripts/bump.jl <major|minor|patch|X.Y.Z> [root]")
    bump(ARGS[1], length(ARGS) == 2 ? ARGS[2] : dirname(@__DIR__))
end
