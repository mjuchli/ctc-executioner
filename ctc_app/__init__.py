# Python 3.15 imports concurrent.futures.ThreadPoolExecutor lazily; once Qt is
# imported first, asyncio (used by the live feeds, e.g. for DNS lookups) finds
# the unresolved lazy object and fails with "'lazy_import' object is not
# callable". Resolving it here, before anything imports Qt, avoids that.
import concurrent.futures

concurrent.futures.ThreadPoolExecutor  # noqa: B018
