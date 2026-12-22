"""Download the real Egyptian coin demo photograph used by MasryCoin Vision."""
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://upload.wikimedia.org/wikipedia/commons/b/b1/1EGP.jpg"
DESTINATION = Path(__file__).parent / "assets" / "egyptian_coins_demo.jpg"


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "MasryCoinVision/1.0 (educational project)"})
    with urlopen(request, timeout=30) as response:
        data = response.read()
    DESTINATION.write_bytes(data)
    print(f"Saved real Egyptian coin photograph to: {DESTINATION}")


if __name__ == "__main__":
    main()
