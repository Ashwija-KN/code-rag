from collections import Counter

from chunker import chunk_all
from eval import evaluate, vector_only, keyword_only, make_hybrid, smart_hybrid

FRESH_PLAIN = [
    {"question": "turn a user's request into one that is ready to send, merging in the session's settings",
     "expected": ["Session.prepare_request"]},
    {"question": "combine proxy and certificate settings from the environment with the ones passed in",
     "expected": ["Session.merge_environment_settings"]},
    {"question": "change a POST into a GET after certain redirect status codes",
     "expected": ["SessionRedirectMixin.rebuild_method"]},
    {"question": "read proxy settings from the computer's environment variables",
     "expected": ["get_environ_proxies"]},
    {"question": "decide whether a web address should skip the proxy",
     "expected": ["should_bypass_proxies"]},
    {"question": "guess the file name from an open file object",
     "expected": ["guess_filename"]},
    {"question": "pull the username and password out of a web address",
     "expected": ["get_auth_from_url"]},
    {"question": "add http to a web address that has no scheme",
     "expected": ["prepend_scheme_if_needed"]},
]

FRESH_IDENT = [
    {"question": "proxy_manager_for", "expected": ["HTTPAdapter.proxy_manager_for"]},
    {"question": "extract_zipped_paths", "expected": ["extract_zipped_paths"]},
    {"question": "unquote_unreserved", "expected": ["unquote_unreserved"]},
    {"question": "_basic_auth_str", "expected": ["_basic_auth_str"]},
    {"question": "prepare_auth", "expected": ["PreparedRequest.prepare_auth"]},
    {"question": "rebuild_auth", "expected": ["SessionRedirectMixin.rebuild_auth"]},
]


def check(sets):
    counts = Counter(c["name"] for c in chunk_all("requests/src"))
    for qs in sets:
        for item in qs:
            for name in item["expected"]:
                n = counts.get(name, 0)
                if n == 0:
                    print("WARNING: name not found:", name)
                elif n > 1:
                    print(f"WARNING: name appears {n} times (ambiguous):", name)


if __name__ == "__main__":
    check((FRESH_PLAIN, FRESH_IDENT))
    for set_name, qs in (("FRESH PLAIN-WORDS QUESTIONS", FRESH_PLAIN),
                         ("FRESH EXACT-NAME QUESTIONS", FRESH_IDENT)):
        print("\n=====", set_name, "=====")
        evaluate("Vector only", vector_only, qs)
        evaluate("Keyword only", keyword_only, qs)
        evaluate("Hybrid 1:1", make_hybrid(1, 1), qs)
        evaluate("Hybrid 3:1", make_hybrid(3, 1), qs)
        evaluate("Smart hybrid", smart_hybrid, qs)