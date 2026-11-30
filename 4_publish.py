# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "rich>=13",
#   "segno>=1.6",
#   "pctx-client==0.4.5",
#   "agent-voyager-project @ https://github.com/portofcontext/agent-voyager-project/releases/download/sdk-python-v0.1.0b3/agent_voyager_project-0.1.0b3-py3-none-any.whl",
#   "avp-cli @ https://github.com/portofcontext/agent-voyager-project/releases/download/cli-v0.8.1/avp_cli-0.8.1-py3-none-any.whl",
# ]
# ///
"""Step 4: compare all three agents and publish them as an AVP eval."""
from lab import step_publish

step_publish()
