# Policy files with TorchScript debug records removed

`torch.jit.save` writes hidden `*.debug_pkl` records that map the scripted code back to the source files of
the exporting machine, including its absolute paths. They are not needed to load or run a policy, so they were
removed from every TorchScript file in this repository (47 files). Only those records were dropped; code,
weights, constants and supervisor settings are byte-identical. `runners/export_neon_v5.py` now removes them on
every export (`runners/strip_debug_info.py`).

Check: each cleaned file and its previous version were run on identical inputs (forward command ramped to
11 m/s, random sensor values, PyTorch inference mode; 3 x 1,500 steps for `final.pt`, 1,500 steps for the
others). The largest action difference was 0.0 for every file. `final.pt` also matches the evaluated export
(`8351fa2d...59ed`) with action difference 0.0, and `runners/reproduce_final.sh` rebuilds it as EQUIVALENT.

Evaluation logs quote the hash of the file as evaluated; use this table to match them.

| File | Previous sha256 | Cleaned sha256 |
|---|---|---|
| `checkpoints/candidates/BT2_20_CBF_DWELL_CAP60_WTX/final.pt` | `ff3d79b5349f814769bb573240dbaecfb91ab9101c2395cfc5209841564d1355` | `a5dcf12512f1f46f3d26f9029e7a9320a5f50d47fb00e4bf9c579b8515596bbb` |
| `checkpoints/candidates/BT2_20_CBF_DWELL_CAP70_WTX/final.pt` | `796e896ab91b04b899d39cd519dec861377942aec54695ffd01be1361c56f1ea` | `ea9e414c24ed27de648f93d75089ff6b4dc09c4d07e91939c891153b915b2aa3` |
| `checkpoints/candidates/BT2_20_R6_CBF25_WTX/final.pt` | `1ed860e50a2035e242335c156c771d49d33bb368b9d2a29101260643072b5ab3` | `02968b2bc2d9a4d97b574a860a06a57696599d6e55e8abfcdad3a2e81bb2f398` |
| `checkpoints/candidates/BT2_20_R6_CBF2_CAP32_WTX/final.pt` | `f62d689942b38617d7ef2231ec3f975587a36b09a1c59dff0b873feab15f8c67` | `e40364e0d5e4c21cab090614b18fa29f555f6d12af005431ae0c4059726cd936` |
| `checkpoints/candidates/BT2_20_R6_CBF2_WTX/final.pt` | `5388f3362ea029015fa038cd2ac98831ac9d0a75745fb598507e630b33cb4de6` | `8db9126e00a0f5dde0cef2f4a0838476fe1209907fd5d34b005c6471e7d26248` |
| `checkpoints/candidates/BT2_20_R6_CBF3_WTX/final.pt` | `a6e04fed99fbf169047708d1209ee3fac99c8e6dc31ecc268c0c99688d4f1e25` | `dc0657059411037da3639afa8b6647bc9ecd4fdea20460cdcd8f8f58a05907ae` |
| `checkpoints/candidates/BT2_20_R6_CBF_DWELL_WTX/final.pt` | `2e353e35f22cc38c8633d550f508b606dab5e0cc7f65efd2c1d57ea4465ec8ff` | `1a7b18e3dde51dd49804a98f82a92c53927479f1aefb68def72033f195cfea28` |
| `checkpoints/candidates/BT2_20_R6_CBF_EXACT_WTX/final.pt` | `5d6cf440b79570c8414a2a9ef99472e4d7d81cbf1ba68a4372a195cb0b42bac6` | `77f457b9cf341d23d59379ec70fa630aba03d225fb59ba80d0b65302241859b5` |
| `checkpoints/candidates/BT2_20_R6_CBF_WIN0_WTX/final.pt` | `0303dad4fa57165a84137633f87b7fac7ffd492b43b237b06b54c6ff20c53184` | `0725af7a1ac0923e785870de198183a96bbed1fe9131ab78731f2c4d7c04004b` |
| `checkpoints/candidates/BT2_20_R6_CBF_WIN35_WTX/final.pt` | `7196ad7640cdb6880ff4b3ce393f61293b0d739d859c62dbccdd0831cae25ce4` | `b66ab62864bcc4ee3f1f3ddfca85a9666c70b0490804bcc6a7215b9185b50a31` |
| `checkpoints/candidates/BT2_20_R6_CBF_WIN38_TRUE_WTX/final.pt` | `fba42d1b8066677e9e9994d6cb258cb65b8a8a9706d37b148641d4d744c4e71b` | `a4e01ba3b7726a7e3b9ecefc1455067511473cf387c9024f972ebb1e980bfccb` |
| `checkpoints/candidates/BT2_20_R6_CBF_WIN38_WTX/final.pt` | `820d9b5480415c73920f9fd47b300ff5ca807c27c1db922eb0e304775c7867dd` | `0d5d492824a85a2dc9892840b34bb8fe6a0e61e41812f9bc64a102b493f29f6c` |
| `checkpoints/candidates/BT2_20_R6_CLEAN40_WTX/final.pt` | `3bd1faca9c1f64c1da9c653162d39a943756ff2e786cf5231d39681d83c8b38e` | `cb3d396b9be3ce92c2de9079c81ff4fa38187380f913731da47c12a174db6a35` |
| `checkpoints/candidates/BT2_20_R6_HYB3538_WTX/final.pt` | `4eef0d8f348b61a00a8ce2e0f758c09773013db5a63e9efe9e3229684f4c8728` | `c9fcc528aa4822010b09fa9057ec149817cb355332ba4d3f59a09e789e71762a` |
| `checkpoints/candidates/BT2_20_R6_S2R_V1_H68_WTX/final.pt` | `9f6bf3d9ff1b035f7ee50245f477186dd312286376b43d66d9b6d6242e6658ad` | `af8a9b420d44f78a1df54e29708630c12d0b55b92ffead18b1d66e6d971d6a09` |
| `checkpoints/candidates/BT2_20_R6_S2R_V1_WTX/final.pt` | `c1264cce12ac1c9d78a2c7e8a2a0ef0e98cbebf7aadbb18a99b7c6d50228cfc0` | `dd377d11d4115f292006a7873415609aa76e57fc00cab89e494c87bc03c1610d` |
| `checkpoints/candidates/BT2_20_R6_S2R_V2_H68_WTX/final.pt` | `a8088905b1097ee955fa82741ade6c985760ab9f762532ce50bbc92965258626` | `8ad0df5e789cc7aa575830cf906d90ae305e96adc1b4c916b9f870c464cef62e` |
| `checkpoints/candidates/BT2_20_R6_S2R_V2_WTX/final.pt` | `32891484fb63bdafe81f3aa634c7952c2d52c2b27f90c0de5b00f0f8d7d4795e` | `2a1e430ee64c8cf7845cf3474e35cb18859547bcbc6ce4a7d98695b4d084d585` |
| `checkpoints/candidates/BT2_20_R6_WIN31_WTX/final.pt` | `3247ceeebfdea8aa1ff2bdb90240bb014ae0320110ee0bec4c6618d9835ecd5d` | `0961033fce35b42ef26ec5f057204f02ceb18decb6968f8feceec8ee7ca5999b` |
| `checkpoints/candidates/BT4_20_R6_WIN35_WTX/final.pt` | `8f14278c8afa21a567bc6ec616b55e2354fa9cf554d2600deca2f0d028677061` | `d21018c8f2db0a16fafc981d80a003351c6410a737b29e61d584642eee916d3c` |
| `checkpoints/candidates/BT4_30_R6_WIN35_WTX/final.pt` | `5cfc3979db0f4254ad8901e9d7075d5a8ee2ac2e10b54788159bfc3cd6dfee81` | `05af7fec64863cc431f294c51be800d3909b95166be365080676198fe403286a` |
| `checkpoints/candidates/BT4_30_R6_WIN38_TRUE_WTX/final.pt` | `3068200869799fc29f3e5038c12f5f075dbb53e55af1b74912d1cf4368a882b6` | `5979df3850ce0f9fea996941e0bcdfd027eda2c23247f969c5cdd3af690b3b4f` |
| `checkpoints/candidates/BT5_30_R6_CLEAN40_WTX/final.pt` | `f0190274ccb20f5ae69f9142dd5b588bd9c6932f97424f82efd58f076b9626a6` | `6327b7e0647a62f74c21bfcc22ab8dafc411653e3413bb05656e95b30265020a` |
| `checkpoints/candidates/BT5_30_R6_HYB3538_WTX/final.pt` | `482aeec80cf29b34bc97450e5f25ddce3e8c4e05dbb472248c5cf2bbb60e5435` | `ff671df20284834af353ec1dd7e3d11c8257c5bc9882ec413f3497bde8996ade` |
| `checkpoints/candidates/BT5_30_R6_S2R_V2_H68_WTX/final.pt` | `b5f275061d1cf35d929e93ac7c493f9e75d743c4e81233d66e8f79731ae6ffc3` | `129babc5039f53f6c3a2e08fe57880ea90c066971f874ef2c6bf137e73937e4c` |
| `checkpoints/candidates/BT5_30_R6_S2R_V2_WTX/final.pt` | `3b0b504d2349f35696909235bf0d878b2604e15e0abc03e16f61ce21d7e32e3b` | `ff982eb8efed384cfbe3f8ffbe83ca91f1789e9eb6d7dad244667238b9eb60e7` |
| `checkpoints/candidates/BT5_30_R6_WIN31_WTX/final.pt` | `00875fb21f506b93b2ac63690af1105504aed0290d1dfa48f1e7cf7155843e24` | `c1a83e554d39f4248e9666245261e60877e615b7499c9e8d61916dca38d54187` |
| `checkpoints/candidates/BT5_30_R6_WIN35_WTX/final.pt` | `04dc95d2015f0df267a11666d16c3b18f3baf90d703f58cb84a2a741f67f1240` | `dba9e1445163ef8b5ac4a2317de30d6d26585b8e6c1ccb3cfae03291a80e2e7f` |
| `checkpoints/candidates/BT5_30_R6_WIN38_TRUE_WTX/final.pt` | `0f85bffed2835b8fb8389bc7b81a4f0c48f9cb118a27acc11bc450ca1694ceec` | `a8834db82434949a8ea83d6c918c6e64fe3919b85f3b4802f5af6912941fdea7` |
| `checkpoints/candidates/BT6_30_R6_WIN35_WTX/final.pt` | `0962386e9f91367a74b08d50cdbeae2d2dc281e80471b8542e106e0e8d74f507` | `d140ea392b4f146951967bbc8077b0480880b8ad33202b443618410f845502a8` |
| `checkpoints/candidates/BT6_30_R6_WIN38_TRUE_WTX/final.pt` | `1ca0e2bff1876c16ec3e71a2fae9adbf110d4eeea3c2cf35aec41eead488adc3` | `cdcae8af4c94ca11ac8516980419761a71951ffd17cdcadba42a52b740b84f46` |
| `checkpoints/candidates/backup_KXB_R6_WTX/final.pt` | `0afd18693b5df517e2237dca7e05a454212157566fa8b2bb86a103aef1b7c64c` | `66395cf4bc2856c212e3b46b402b3ba2a1ab5353c5c7709419e1a866f5bce175` |
| `checkpoints/candidates/backup_XC50_R6_WTX/final.pt` | `63bdb5e2c00a84b6ba53e3b8b5e5c53851b57e5a0b5a54a6140c83638bab17e9` | `829a0304fccb8f275b6067032afda16837161979b0b774eb63224dd8f40b4da9` |
| `checkpoints/candidates/candidate_H13_R5_XC50MID_WTX/final.pt` | `d807b1738ae53ef4ce20f837d01699d4671b17382565d1e9e0226d4da9e2e532` | `aa55e19b3c8c66cd7cf02deb40ecfd531cd221fb4d45b2b0f3db12523ce3fb1a` |
| `checkpoints/candidates/candidate_H13_V2_PAYLOAD_WTX/final.pt` | `42667db2e3c0d37901060182f0ae677b2e94a8fea498be1ddba899c94d91721c` | `d86b801f4b79508f813f5337322881ecd039beedccdf65094a8e076d5f134958` |
| `checkpoints/candidates/candidate_H14_R9_DRIFTFIX_WTX/final.pt` | `e8d35ff8287bdb91719e5594ee79edf7936adf349023cf74021b822a044e2618` | `08f904d07c5293eddf86d036ee20f935ee310a04bec4005e22bee78b73bc07d0` |
| `checkpoints/candidates/candidate_H15_R10_LANEFIX_WTX/final.pt` | `01b75d726f88849d7c62880fbae1ce1144b6cf453f5781a84b9e4db4125790e8` | `afd9362c3550dc8d997bacb25edfa7d4a272e11df816c409846ebe2fd8ed709a` |
| `checkpoints/candidates/fallback_V5_M100_H100_WTX/final.pt` | `caf24a0d0d8bc35492ff4375e2ea2dcea14561b56e4cc73e7bafb4b8cb54c711` | `390df5998f97bd42c715f8f6eccfe1678bf7acf35d60a00d0b511a40d55a4603` |
| `checkpoints/candidates/primary_BT2_20_R6_CBF_WTX/final.pt` | `94dc437b97b2d4422b0dd51db7791cb0f5c3828464920df8f7a3d38b3b8a8da5` | `894858adc400853e37473515356a494aebcbc68843f4262019f1d0ffd93748d3` |
| `checkpoints/candidates/primary_BT2_20_R6_WTX/final.pt` | `a0e71292b498e0969ac5b5c0a0936a3df47aed92f82e45d572c8311237f081be` | `8632a28c78422393e710dd1cd6a2ececb36142bdbefccd9bc58a7fa576b27754` |
| `checkpoints/candidates/primary_KEXT5_M200_H5_100_WTX/final.pt` | `4ccd50a03cb676f696e3af1b09e211ff9e34d394131e6cece5d6be92a8da9a85` | `a5f604048a7bb19b299ab2df9ebc8e2fb95f585274ae8f8efa2bf9346b4c98ae` |
| `checkpoints/candidates/primary_KXB_R6_WTX/final.pt` | `0afd18693b5df517e2237dca7e05a454212157566fa8b2bb86a103aef1b7c64c` | `66395cf4bc2856c212e3b46b402b3ba2a1ab5353c5c7709419e1a866f5bce175` |
| `checkpoints/candidates/primary_TERM_SC_50_WTX/final.pt` | `ca2032d7c2ad946dd99d9f8020d739acc3d8bae541e8aecbb98ca81678dcb0da` | `55a268c75d9197e2e8ba2aa8219e078b047cf165c172e07d98b7dc73818f489d` |
| `checkpoints/candidates/primary_V5_MID100_WTX/final.pt` | `ce1fbd31d50a4aa8e6283381b63183bc791c8cb11631527ba904e0dcac295c91` | `a506b1ba2871920995c5661296e6d0ad481a56ada672d7c482961e2421f9e6d2` |
| `checkpoints/candidates/primary_XC50_R6_WTX/final.pt` | `63bdb5e2c00a84b6ba53e3b8b5e5c53851b57e5a0b5a54a6140c83638bab17e9` | `829a0304fccb8f275b6067032afda16837161979b0b774eb63224dd8f40b4da9` |
| `checkpoints/composite_source/V5_MID100_WTX_final.pt` | `ce1fbd31d50a4aa8e6283381b63183bc791c8cb11631527ba904e0dcac295c91` | `a506b1ba2871920995c5661296e6d0ad481a56ada672d7c482961e2421f9e6d2` |
| `final.pt` | `7196ad7640cdb6880ff4b3ce393f61293b0d739d859c62dbccdd0831cae25ce4` | `b66ab62864bcc4ee3f1f3ddfca85a9666c70b0490804bcc6a7215b9185b50a31` |
