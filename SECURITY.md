# Security Policy

## Supported versions

Only the latest release on the `main` branch receives fixes.

## Privacy

SignNet II runs entirely on your computer. Webcam frames are processed in memory and are never saved or sent over the network.

## Reporting a vulnerability

Please do not report security problems in public issues. Use GitHub's private vulnerability reporting instead: open the repository's **Security** tab and choose **Report a vulnerability**. Include the steps to reproduce the problem and the version you used.

You can expect an acknowledgement within a week. Once a fix is ready, it will be released and the report credited unless you ask otherwise.

Note that `models/sign_to_text.joblib` is a pickle file. Only load model files you trust, because loading a pickle can run code.
