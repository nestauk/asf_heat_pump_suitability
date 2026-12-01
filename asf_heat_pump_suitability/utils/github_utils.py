from github import Github, Auth


def get_str_latest_release(token: str, repository: str) -> str:
    """
    Get the tag name (e.g. v.1.0.0) for the latest release of a given repository.

    Args:
        token (str): GitHub API token
        repository (str): path to repository, e.g. "nestauk/asf_heat_pump_suitability"

    Returns:
        str: tag name of latest release
    """
    # Use an access token
    auth = Auth.Token(token)

    # Create a GitHub instance and get repository release
    g = Github(auth=auth)
    repo = g.get_repo(repository)
    latest = repo.get_latest_release()
    g.close()

    return latest.tag_name
