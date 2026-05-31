#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

URLS=(
  "https://tianchi-jupyter-sh.oss-cn-shanghai.aliyuncs.com/file/opensearch/documents/65347/3D-FRONT-texture.zip?Expires=1779296229&OSSAccessKeyId=STS.NYXSi9oaeVnC5X9EmHLQqsGGF&Signature=6zWfKcI70WunMsT8vCI%2FDrxAffE%3D&response-content-disposition=attachment%3B%20&security-token=CAIS0wJ1q6Ft5B2yfSjIr5rtGNONgr5E4ayoN36IoW0dQN5dnILspDz2IHhMeXdvCeAfsvs1lG9W7vYYlrp6SJtIXleCZtF94oxN9h2gb4fb43BzMWWI08%2FLI3OaLjKm9u2wCryLYbGwU%2FOpbE%2B%2B5U0X6LDmdDKkckW4OJmS8%2FBOZcgWWQ%2FKBlgvRq0hRG1YpdQdKGHaONu0LxfumRCwNkdzvRdmgm4NgsbWgO%2Fks0aH1Q2rlbdM%2F9WvfMX0MvMBZskvD42Hu8VtbbfE3SJq7BxHybx7lqQs%2B02c5onAXQYBs0zabLCErYM3fFVjGKE5H6Nft73wheU9sevOjZ%2F6jg5XOu1FguwGsiZLaaEuccPe1bZRHd6TUxylWQCVsit%2F%2FK0O1dMK5q47msugW56BMxZYrhuwxOFJFi407GlNJVaL3m9IH%2FgR7RHcmfDuQfznHTgNf3pwUvcagAEvfW7ZBJtOdtWFsiAX1D26Cv8vUWbpLEXPCcaOe48A0%2FCUcZfzphIjzyIJ5HrUiloJw9EoYzlBFA%2BFvEj05i5EwY%2BO2zoYWxIty2EPcaY%2F8nYhW1Y41QI%2FAjHDxvwE3hu7Pe2f95TntyHtxPI97EJ7VChvj9BJ3QHF5l4wr6ywViAA"
  "https://tianchi-jupyter-sh.oss-cn-shanghai.aliyuncs.com/file/opensearch/documents/65347/3D-FRONT-readme%281%29.md?Expires=1779296237&OSSAccessKeyId=STS.NZ2ZNAGT9drfy9FvqJ2P5LzY7&Signature=i%2FaHGGt%2F4P%2FKCneAHZBv1c3FpGY%3D&response-content-disposition=attachment%3B%20&security-token=CAIS0wJ1q6Ft5B2yfSjIr5mHEfT1qosY07CNex%2F3knEfPt8Zo7%2Fy1Tz2IHhMeXdvCeAfsvs1lG9W7vYYlrp6SJtIXleCZtF94oxN9h2gb4fb4ykyG2WI08%2FLI3OaLjKm9u2wCryLYbGwU%2FOpbE%2B%2B5U0X6LDmdDKkckW4OJmS8%2FBOZcgWWQ%2FKBlgvRq0hRG1YpdQdKGHaONu0LxfumRCwNkdzvRdmgm4NgsbWgO%2Fks0aH1Q2rlbdM%2F9WvfMX0MvMBZskvD42Hu8VtbbfE3SJq7BxHybx7lqQs%2B02c5onAXQYBs0zabLCErYM3fFVjGKE5H6Nft73wheU9sevOjZ%2F6jg5XOu1FguwGsiZLaaEuccPe1bZRHd6TUxylWVCKYUllUtpcfmjtMhpkcewzBHW%2B9WxDgcky405uMb0Hs%2B5qomV0IWDbEPCetTaXFqJhTAPnR4MDrnpwUvcagAGXdGR5GTl2ZtpzmfvcFAxkQYvPmTaDB4r7yZxoWj%2BCKve9%2BRSuPHitvapzl5WkSaUu7VbmlSxHwDjKM1jy6xT4PzDuN2rClhtXi6TqtdT13fgieSfHB3kPvXmUDowCNA3BzSKOJ2MQzzkkVppC%2FzJzyzTaUlMAg73RwyWxtBjUpSAA"
  "https://tianchi-jupyter-sh.oss-cn-shanghai.aliyuncs.com/file/opensearch/documents/65347/3D-FUTURE-model-part1.zip?Expires=1779296264&OSSAccessKeyId=STS.NZSAamRTVaXVBNYEaM7TYEUdJ&Signature=bAldVlYl1D6j0ON8WMzz3UujaWk%3D&response-content-disposition=attachment%3B%20&security-token=CAIS0wJ1q6Ft5B2yfSjIr5nmCtvZv4t31pq9QGjooWEYO9t1qpDPqDz2IHhMeXdvCeAfsvs1lG9W7vYYlrp6SJtIXleCZtF94oxN9h2gb4fb4zsqG2WI08%2FLI3OaLjKm9u2wCryLYbGwU%2FOpbE%2B%2B5U0X6LDmdDKkckW4OJmS8%2FBOZcgWWQ%2FKBlgvRq0hRG1YpdQdKGHaONu0LxfumRCwNkdzvRdmgm4NgsbWgO%2Fks0aH1Q2rlbdM%2F9WvfMX0MvMBZskvD42Hu8VtbbfE3SJq7BxHybx7lqQs%2B02c5onAXQYBs0zabLCErYM3fFVjGKE5H6Nft73wheU9sevOjZ%2F6jg5XOu1FguwGsiZLaaEuccPe1bZRHd6TUxylWSA4IYFsyAht5%2F5PgYmu1w69ztNUSEVKZHizAdSM0zPpeWyIIIvei5pV6vcbgiuuk5PkSFbn1blVDnpwUvcagAFHs3tHUZSVyz5sOcjs6xkbTDVx1IGXQuNuqIzy3rB2KkA6HQqTLFJO459eKWNrz00H7U6coANNRxn%2F63WzUNirrqB9sSjADkfSvo%2B034JFZ9rklAo1x4XpXA5fXyZmpt1spSZcQHyww2HyaJhzfH%2BRcT7vvrvK8QOIRLhZXCIykiAA"
  "https://tianchi-jupyter-sh.oss-cn-shanghai.aliyuncs.com/file/opensearch/documents/65347/3D-FRONT.zip?Expires=1779296270&OSSAccessKeyId=STS.NYvL982P7G385VXJ3LEfvnySi&Signature=yyCL%2BiWOmOQZpHsQ6phaCA8RUQA%3D&response-content-disposition=attachment%3B%20&security-token=CAIS0wJ1q6Ft5B2yfSjIr5rDB4OM348W8PHTN3DprjMZSelagbz4izz2IHhMeXdvCeAfsvs1lG9W7vYYlrp6SJtIXleCZtF94oxN9h2gb4fb4xVJZGSI08%2FLI3OaLjKm9u2wCryLYbGwU%2FOpbE%2B%2B5U0X6LDmdDKkckW4OJmS8%2FBOZcgWWQ%2FKBlgvRq0hRG1YpdQdKGHaONu0LxfumRCwNkdzvRdmgm4NgsbWgO%2Fks0aH1Q2rlbdM%2F9WvfMX0MvMBZskvD42Hu8VtbbfE3SJq7BxHybx7lqQs%2B02c5onAXQYBs0zabLCErYM3fFVjGKE5H6Nft73wheU9sevOjZ%2F6jg5XOu1FguwGsiZLaaEuccPe1bZRHd6TUxylWWBf%2BIhsyAht5%2F5PgYmu1w69ztNUSEVKZHizAdSM0zPpeWyIIIvei5pV6vcbgiuuk5PkSFbn73E80npwUvcagAGyCYH9zwFphN%2F2PmhTjPu%2BjqN%2BUbMs0J%2B%2BbBn4Xk6gpFXdFbOgHyr8zMGoX0n81%2BxsKB5peXhQ3DXh3c9NMktTkaWAwF0Z9cCHUMASEbgRsEHTCk2F3flezGY26DvT3SxzYyfBXSez0Po%2F0SC6%2F7%2B3OH%2FqV9hpUhIh7Xi88wimlyAA"
)

download_with_wget() {
  local url
  for url in "${URLS[@]}"; do
    wget --content-disposition -P "${SCRIPT_DIR}" "${url}"
  done
}

download_with_curl() {
  local url
  for url in "${URLS[@]}"; do
    (
      cd "${SCRIPT_DIR}"
      curl -L -O -J "${url}"
    )
  done
}

main() {
  echo "Downloading FRONT-3D assets to: ${SCRIPT_DIR}"

  if command -v wget >/dev/null 2>&1; then
    download_with_wget
    return
  fi

  if command -v curl >/dev/null 2>&1; then
    download_with_curl
    return
  fi

  echo "Error: neither wget nor curl is installed." >&2
  exit 1
}

main "$@"
