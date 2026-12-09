# Security

PapinVox reads files that may come from others: saves (`.vxs`), replays and
MagicaVoxel models and scenes (`.vox`), prefabs (`.vxp`), sound files
(`.ogg`, `.wav`), the settings file and appearance recipe files. A file that makes
the engine crash, hang, use unbounded memory or write outside its folder is a
security bug.

Please report such bugs privately, through the repository's **Security** tab
("Report a vulnerability"), not in a public issue. Include the file or the
steps that trigger it. You will get an answer within a week.

Only the latest release on `main` receives fixes.
