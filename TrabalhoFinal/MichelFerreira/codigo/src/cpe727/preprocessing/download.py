"""Download C-MAPSS trajectory files on demand."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from cpe727.preprocessing.entities import DatasetFiles

CMAPSS_BASE_URL = "https://raw.githubusercontent.com/SumantMalekar/CMAPSSData/master"


def download_cmapss(
    destination: str | Path,
    subset: str = "FD001",
    base_url: str = CMAPSS_BASE_URL,
    timeout: float = 30.0,
) -> DatasetFiles:
    """Download the three files for a C-MAPSS subset if they are missing.

    Args:
        destination: Directory in which to store the dataset files.
        subset: C-MAPSS subset, from FD001 through FD004.
        base_url: URL of the directory containing the C-MAPSS text files.
        timeout: Network timeout in seconds.

    Returns:
        Paths to the training, test, and test RUL files.

    Raises:
        ValueError: If the subset is invalid.
        OSError: If downloading or writing the files fails.
    """
    if subset not in {"FD001", "FD002", "FD003", "FD004"}:
        raise ValueError("Subset must be FD001, FD002, FD003, or FD004.")

    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    files = DatasetFiles(
        train=directory / f"train_{subset}.txt",
        test=directory / f"test_{subset}.txt",
        rul=directory / f"RUL_{subset}.txt",
    )
    paths = (files.train, files.test, files.rul)
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return files

    with TemporaryDirectory(dir=directory) as temporary:
        temporary_path = Path(temporary)
        for path in missing:
            url = f"{base_url.rstrip('/')}/{path.name}"
            with urlopen(url, timeout=timeout) as response:
                with (temporary_path / path.name).open("wb") as output:
                    shutil.copyfileobj(response, output)
        for path in missing:
            (temporary_path / path.name).replace(path)

    return files