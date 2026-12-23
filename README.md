# Jamuary 2027
A jam a day, all through January.

## Post a jam
1. Name the file with the date and a title: `070127-head nod.mp3`
2. Upload it to the `jams` folder. The message box is the jam's note, if you want one.

The date, title, waveform, length, volume and day count are worked out from the file, and the site updates itself.

Each jam also gets a sleeve on its own: a colour for the week, grooves drawn from the track, and an object that suits how bright it sounds. No object is used twice, and adding a jam leaves the earlier sleeves alone.

GitHub's upload page takes files up to 25 MB, so use MP3 for longer jams.

To add or change a note later, edit `notes.txt`. If a file name has no date, GitHub marks the run as failed and names the file; the rest of the site still updates.

## Set up once
In the repository's Settings, under Pages, choose "GitHub Actions" as the source.

## Run it locally
`python3 build.py && python3 -m http.server -d dist` (needs ffmpeg and numpy)

## Credits

The sleeve objects are from the Smithsonian National Museum of American History, released as CC0 through Smithsonian Open Access. `assets/objects.json` links to each record. Font licences are in `assets/FONT-LICENCES.txt`.
