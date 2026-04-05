# WSL Git Credential Setup

So that `git push` works from WSL without pasting tokens in chat.

## One-time setup

```bash
git config --global credential.helper store
echo "https://larsablixth:YOUR_TOKEN@github.com" > ~/.git-credentials
chmod 600 ~/.git-credentials
```

Replace `YOUR_TOKEN` with a GitHub Personal Access Token (scope: `repo`).
Create one at: github.com → Settings → Developer settings → Personal access tokens → Tokens (classic)

## Test it

```bash
cd ~/battery-ml-policy
git pull
```

Should work silently. After this, all repos — including from Claude Code on iPhone — push and pull without prompts.

## If WSL is reinstalled

The `.git-credentials` file is lost. Repeat the setup above with a new token.
Keep this file as a reminder of what to do.
