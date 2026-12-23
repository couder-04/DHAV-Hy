# D12 plots — design documents

Figures for `D12_design_docs_writeup.md`. Source: `figures_src/d11_d15.py`.

## 1. Where to look in the knowledge file

![Knowledge sections](figures/d12_knowledge_sections.png)

The 10,440-line `DHAV-Hy_project_knowledge.md` by section and appendix, so you can jump to the part
you need rather than reading it.

Compiled 5 Dec. Claims inside it are tagged `[measured]`, `[code]`, `[computed]`, `[assumed]` and
`[organiser]` — use those tags. Appendices A–W are sanitised copies of other documents, with
0 token patterns and 0 Drive links remaining. One correction: the file's own claim that it was built
from "chat plus Mac plus Discord" is wrong, because §14.1 says the chat was not readable.

## 2. 117 documents, 86 % of the bytes in one folder

![Document bytes](figures/d12_doc_bytes.png)

Byte count per documentation folder. `pulsar-design/reports/` alone holds 86 % of the total — 8.34 MB
of JSON plus 2.57 MB of HTML.

Size is not weight here. Pulsar stops on 30 Nov with S4 untrained, so none of that bulk describes the
shipped `final.pt`. No document in D12 records a physical-robot result.
