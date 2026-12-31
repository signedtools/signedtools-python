"""SignedTools: exact, signed answers for AI models.

    from signedtools import Client
    st = Client()
    st.call("math.fraction", op="add", a="1/3", b="1/6")["fraction"]   # '1/2'

See README.md, or https://signedtools.com/docs.
"""

from signedtools.client import Client, Result
from signedtools.errors import SignedToolsError
from signedtools.receipts import check, verify_receipt

__version__ = "0.1.2"
__all__ = ["Client", "Result", "SignedToolsError", "check", "verify_receipt", "__version__"]
