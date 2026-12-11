# Installing Tiny Stories on a KaiOS phone

This is a manual install for a jailbroken KaiOS 2.5 device. The working device
was a Nokia 8110 4G (TA-1048) jailbroken with Gerda, with ADB access. It is
not a normal store install, and a stock phone may not be able to run it. The
paths and registry schema below are the ones that worked on that phone.

The app is pure JavaScript; it does not use WASM. It needs about 9 MB unpacked
and 3.3 MB zipped, plus about 3.7 MB of model weights.

## 1. Get the app

Use the ready-to-install zip `dist/llm.gaiamobile.org.zip`, or rebuild it:

```sh
python3 scripts/package_app.py
```

The zip must contain `manifest.webapp` at the top level. Check with:

```sh
unzip -l dist/llm.gaiamobile.org.zip
```

## 2. Connect ADB

Enable USB/ADB access as required by the device and its jailbreak, connect it,
and check:

```sh
adb devices
```

You should see the serial number followed by `device`. The webapp registry is
root-owned; if you cannot write it, the device needs root/adb root or `su`.

## 3. Copy the files

```sh
adb shell mkdir -p /data/local/webapps/llm.gaiamobile.org
adb push dist/llm.gaiamobile.org.zip /data/local/webapps/llm.gaiamobile.org/application.zip
cd app
adb push . /data/local/webapps/llm.gaiamobile.org/
```

The working phone has both the loose files and `application.zip`. The zip is
the packaged form; the loose files are what the app manager uses in this
setup. If you only push the zip and the app does not appear, push the loose
files too.

## 4. Add the registry entry

Back up the registry first:

```sh
adb shell cp /data/local/webapps/webapps.json /data/local/webapps/webapps.json.bak
```

`webapps.json` is a JSON object keyed by app id, not an array. Add an entry
like this; the values below are the working entry. Change the id/localId if
you are installing elsewhere.

```json
{
  "llm.gaiamobile.org": {
    "origin": "app://llm.gaiamobile.org",
    "installOrigin": "app://llm.gaiamobile.org",
    "receipt": null,
    "installTime": 1797012593989,
    "updateTime": 1797013897604,
    "manifestURL": "app://llm.gaiamobile.org/manifest.webapp",
    "localId": 1047,
    "appStatus": 3,
    "manifestHash": "1995107f69c3a3b9bb3f421a7ef5a230",
    "basePath": "/data/local/webapps",
    "id": "llm.gaiamobile.org",
    "removable": true,
    "kind": "packaged",
    "enabled": true,
    "name": "Tiny Stories",
    "csp": "",
    "role": "",
    "userAgentInfo": "",
    "widgetPages": [],
    "redirects": null,
    "additionalLanguages": {},
    "installerAppId": 0,
    "installerIsBrowser": false,
    "installState": "installed",
    "storeId": "",
    "storeVersion": 0,
    "blockedStatus": 0,
    "downloading": false,
    "readyToApplyDownload": false
  }
}
```

Important fields:

- `manifestHash` must be the md5 of `manifest.webapp`:
  `md5sum app/manifest.webapp`. The working hash is shown above.
- `localId` must be unique; 1047 is this app's id on the working phone. On a
  fresh registry, use a free number (max existing + 1).
- `basePath` is `/data/local/webapps`; the app files are in
  `/data/local/webapps/llm.gaiamobile.org`. If your build does not find the
  manifest, try setting `basePath` to the app directory
  `/data/local/webapps/llm.gaiamobile.org` and make sure the manifest is there.
- `appStatus: 3`, `installState: "installed"`, `enabled: true`, and
  `kind: "packaged"` are the values used by the working install.

To write the edited registry back, push it to `/data/local/tmp/` and copy it
into place, or edit it over ADB, keeping all existing entries and valid JSON.
A malformed `webapps.json` can prevent apps from appearing, so keep the backup.

## 5. Reboot and open it

Reboot the phone, then open Tiny Stories from the app drawer/launcher. If it
does not appear, check that the JSON is valid, that the id/basePath/hash match,
and that the manifest and assets are in the app directory.

## Caveats

- This is a test/project install, not supported packaging.
- The phone was jailbroken with Gerda; whether a stock 8110 4G would run it
  is unknown and was not tested.