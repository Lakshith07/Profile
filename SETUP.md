# Setup (5 steps)

1. **Create a repo named exactly your GitHub username** (e.g. `github.com/janedoe/janedoe`) and upload everything in this folder.
2. **Edit `README.md`** – replace `YOUR_USERNAME` (3 places) with your username.
3. **Edit your details** in the `PROFILE` block at the top of `make_ascii.py`, then regenerate:
   ```bash
   pip install opencv-python-headless pillow numpy scipy
   python make_ascii.py your_photo.png      # rewrites light_mode.svg + dark_mode.svg
   ```
   Tweak `CROP_TOP / CROP_H / CROP_CX` (crop) and `FACE_GAMMA` (darker/lighter face) if you want a different framing.
4. **Create a fine-grained Personal Access Token** (Settings → Developer settings) with *All repositories* access and
   read-only: Commit statuses, Contents, Issues, Metadata, Pull requests; account: Followers, Starring, Watching.
5. **Add 3 repo secrets** (Settings → Secrets and variables → Actions):
   `ACCESS_TOKEN` (the token), `USER_NAME` (your username), `BIRTHDAY` (`YYYY-MM-DD`).
   Then run the *Update profile stats* workflow once from the Actions tab.

Do **not** upload the `repository_archive.txt` / hashed cache file from the reference project –
those are your partner's personal stats. Your own `cache/` file is created automatically on the first run.
