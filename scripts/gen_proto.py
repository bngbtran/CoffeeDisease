"""Generate Python gRPC stubs from protos/vision.proto into src/vision/proto/.

python scripts/gen_proto.py
"""

import re
import sys
from pathlib import Path

from grpc_tools import protoc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "vision" / "proto"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "__init__.py").write_text(
        '"""Generated gRPC stubs (scripts/gen_proto.py). Do not edit."""\n', encoding="utf-8"
    )
    code = protoc.main(
        ["grpc_tools.protoc", f"-I{ROOT / 'protos'}", f"--python_out={OUT}", f"--grpc_python_out={OUT}",
         f"--pyi_out={OUT}", str(ROOT / "protos" / "vision.proto")]
    )  # fmt: skip
    if code != 0:
        return code
    grpc_file = OUT / "vision_pb2_grpc.py"
    text = re.sub(
        r"^import vision_pb2 as", "from vision.proto import vision_pb2 as", grpc_file.read_text(), flags=re.M
    )
    grpc_file.write_text(text, encoding="utf-8")
    print(f"generated stubs in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
