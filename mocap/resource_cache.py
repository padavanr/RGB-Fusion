"""Cache aliases for reviewed policy/logging-only changes.

Match complete file bytes: later numerical edits automatically invalidate caches.
Do not add aliases for changed inference algorithms or settings.
"""
from .storage import sha256

POLICY_ONLY = {
    "6d2702884592ca28a6fba2875b24dc2afd7ef149f8bfb24ac11acb95d9c60f0f": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a",
    "61da72ab4b9ea248ee5c79eefee6282b91c7dc1773fcf72e9186d382893c4f04": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a",
    "a0fa66d293dde00400c3367fc68cb6b9faeae591c87cabeeb8e06a0bf9f5feaa": "d0d32032fad3470cc4801134d4bf4fafdf8bfc5bc805228ece5cc8dabe4f370e",
    "0b479a3a33a4f4df3804ee57e233f314dd5554044c1af6a274317878241fc972": "6c1de70d9628ae41528a4494de39034764e0b938982d61c7470e631a371f4435",
    "f47c0da4b7f7671931174e2aaf8ed09a7d1fde1047fd3c07d96065b8cc14425b": "3125b5a360d71c229a958a553548af0f03c82b58698f1b758a14f2048a2f7e92",
    "7cf59b6f095e76bbaf372664659a0fe4810a499473e06db64056cf4865bdd4d6": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a",
    "951f52af4e4820ab63cda224dbda7b6e3d464a3d893a81759d89b99226546e1e": "6c1de70d9628ae41528a4494de39034764e0b938982d61c7470e631a371f4435",
    "a2fb18686236d6852df13f03b95890860e961b63072d809eeaf5cd3331edd6bc": "3125b5a360d71c229a958a553548af0f03c82b58698f1b758a14f2048a2f7e92",
    "3d166c1b0807397328f82f973b7617118b3c35d6435f4f85036bd8be2925268a": "d0d32032fad3470cc4801134d4bf4fafdf8bfc5bc805228ece5cc8dabe4f370e",
    "86e0f23ca7a6d06bf177436bf8d2a8462577a8f151d3bdc7380c63dcdef016a3": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a"
}


# UTF-8 log streams change no SAM features. Complete-byte matching means
# any subsequent numerical edit still invalidates the affected cache.
LOGGING_ONLY = {
    # Worker diagnostics and UTF-8 output only.
    "17aa8fe0702554071c70b348eb3caea421c16dfd2051de52e30ade4be14138cf": "883d9dde808cf27c86611cb85f0e28ffcb3541639d417d2f68c4c7e1b2d00855",
    "db6fd57ca78c6dfab27142b9e99db207fcc1021933f1c4cfeb599c5fdad321ed": "c1abd10ec3143cfa7d7b97283a461fa858b73f55338cde7d7842cf030eff0b95",
    "141809da55236c2cbbf3f26f9e925362bcac6197d3883406347fa6b3ac7b7174": "319f211033a21d0fa1a83dd01a45676844df93cf95680e0d9fb7242883e3ba42"
}


# Download callback plumbing changes no MAMMA inference inputs.
# These aliases match complete reviewed bytes, never arbitrary later edits.
DOWNLOAD_PROGRESS_ONLY = {
    "c3b12bed270ffea56272e750b234e06c6c49ce7eea980d0520dd0c8180c517aa": "e98a7df6d9396ee5d8ef9411b76cf899497f6c873955812b18b7439376da2e0d",
    "8252ef60d906f1c36a8d3b832fbdf9da8204bedf66d3adecb55de52580121413": "5c90318cfc520bfad4f84d0239a47bdc38b95be14f2f3fc79baf9d9c7e9f32ba"
}


# RIFE opts into a separate MAMMA identity. The original FFmpeg command is unchanged.
DEFAULT_VIDEO_PREPARATION = {
    '8787f0a0f4542a45509f6af5215767ec4929b3430144643aa953f3261765627d':
    '8252ef60d906f1c36a8d3b832fbdf9da8204bedf66d3adecb55de52580121413',
}


# Camera adjustment is opt-in. Adjusted artifacts validate their transform separately.
CAMERA_ALIGNMENT_COMPAT = {
    "3bc1645352b6210898ff91eba2ac2936f19dac7323ea8f8dde4f4f0d0c8ca8e7": "6fb33f433ece03ef19099a86d803a31a2b67ac23c70aa95a892906afc20e4d7a",  # flow_correction.py
    "af842335ab58b275103d7ebc8d01bfe33a2c983b2f9c3a1731bb57a7f8942a8a": "7b25e1eb57ed810bdf995a918d7b7633e7e558c25f982ba273f7d64783105ec3",  # correction.py
    "5eb2b7e0dd378767aab348bb318dfaf7a6ab198f1ef92ee63189e93c88d4d923": "feec558f7957911972a548ac104d45bee277ef91fe998486dc19d9c4f65df8d3",  # mesh_data.py
}


# Finger smoothing is opt-in. Smoothed export bones follow the new corrected result.
FINGER_SMOOTHING_COMPAT = {
    "61a75f5de5cc14b9b2ce36fd8f3c44063ee42a0962a7ad4bf51b4f59f40f0902": "35be7304c000c4ee9eb68b6f8d9538134cd8a40f33583ab4c336c70f056fa6d5",  # worker.py
    "044a229561dbad3d393d1b1ed4a4ab4cf54d296f3e3638547ba51fba3767379a": "a39b8c258dd5fd9d406664910500a854a66c230914e33afeb4f371a68047845f",  # worker.py on main
    "e7011b3bff42b904a8f4afadbb8bb3d8fb6ce49cdc101cef6d5b355228644981": "bb049095a7188ddc31b5d5ab6133aaefb761c180f8e01c7b7dda36d7fb086c02",  # correction_settings.py
    "11e4f3b25391a661dc50411f50d509548d08019b39b000a03930ca52834c2a8d": "bb049095a7188ddc31b5d5ab6133aaefb761c180f8e01c7b7dda36d7fb086c02",
    "9dca043851da4059ab6c7026bec94b7ec9518bf4728acbc052d491546613876b": "6293c315aa11ab0bee8481d004bb77e0ffc1d05a193b40b29c2dd342ae511529",  # mixamo_data.py
    "73cd3c7178d0c1cf514d0f4d10d9a4325095689646df4e404f4a9c79aa931735": "6293c315aa11ab0bee8481d004bb77e0ffc1d05a193b40b29c2dd342ae511529",
    "b4fe1235ba68a52f03456a90cb27e3aa3419430b52b56aa50f3ffb7d5c652d4d": "987790a15c6fed5870cb73b77e049edcfcf8cad606ac2050bd709d48905df90b",  # flow_correction.py
}

# Previously generated Auto receipts are valid for these exact opt-in lens revisions.
# Manual receipts carry the calibration separately. Unknown revisions keep their own digest.
LENS_AUTO_COMPAT = {
    '0ff157277b3ba4d2f1a4d45baf7e331655d3e1f196da866b70d2a6a201eda3bc': '044a229561dbad3d393d1b1ed4a4ab4cf54d296f3e3638547ba51fba3767379a',  # worker.py
    'd1cfb0d2850c9ba009ac0f8098f553faaef6a4811bac4cd9bc641b0b3509e3f4': 'bec411f14b322b037fac15b1604e13ec4736e4fea82d70c06d54dd2a0bee6af7',  # worker.py
    '84aed87498bce671f90a4bc24d791a4f2e0ad079f3388d68256c1fb786f44476': 'b049dad7addc57a8c38840b43c1e8979b7a60263a49bf9084de51734b4fe4c7e',  # worker.py
    '9f582ca95f079d18b7de4c3d28979196cb30c20a425fef2561e8306361c98908': '3e56abbc1e935837b274298a457c18f3e20376e81a001c8686503b7e9f81583a',  # engines.py
    '8fb9c81a44db9bfa8435b8e66dbc88739bb6de115a86156f0f5d0cf4c84e2724': '6b38a1d3e5235ff1488a1e486007a240e4ebf3b7fe9512bddcbbe0d14675a5d6',  # engines.py
    'b9d6432592a91c4c3774a8aadef925264ea4cfc0dfbde27c904e69d5c1ea11c0': '77c7162093f5bbf9b4dba46287f6542d5069cd3aef24444f531eac94335bd82f',  # exmr_backend.py
    '22673928cb6cc9a9d4235875bbfcc1351f339f51c957e803bcceb6acddeddbae': 'd41918f565001c5d2773aa205e80794300f51bf5f6ff19d70f5e900f816f8662',  # exmr_backend.py
    'aeaeab0890e19071d07049a3c6932dca257ab0725a04fcbd67f54787844d1fc1': '6fa25021e9772fd7affe95e07d6157d8c5037a17d9c888d664db9b99ead2253b',  # exmr_camera.py
    'cff505f1a9aced820800cf947bebbccdb3c018ea872ec8311670ec2aadcd8a9b': '4ac78a13544a73b777265e51e09da8fe57634f0860d2bef875e477183424f149',  # exmr_camera.py
    '8b3781f6c5c5559b752d7ffa9dcad668a4a1853a3171a6ae2b9705720f863813': '236871c6478d983543326eb8ee1f076caa922cfd69ac101953870b621422de8c',  # visual_odometry.py
    'aa35d470bb113a545633a123633cc7878fda9bbb11d7243da1876473dc496742': '515d10936d35d33abd894a0709297637a70c4b9b6e65e16e7f75763bfd613fd4',  # visual_odometry.py
    'eeae9927d1f45b55cfa64b49937e0d26759b7679b4866b33f14e1ef5cfd39343': 'dcfadc134bc7beaed8b0253e2bde5eb26fdf41d8a376b0c5d0dfe0f008c6376a',  # RGB_MOCAP_PROVENANCE.json
    '2230231f549a5bcbbd5d6631a2303766ff811da4aaff6a354923e8856c974339': '90ef0f35e4b07c62f371e3efeca8c4cedbdf0c7e4840eea29cc11a7776df5e73',  # RGB_MOCAP_PROVENANCE.json
    'ac3c0b9ff76bd9825fc324fbd1598f22a12d1f9c3e48fc88d127347e9f73748a': '6300b9920d7981218791e9dd580a5ff61ff6472bb4cf54bc28ab3f774484ec5d',  # camera
    '543243a8d9f57341623cb8bdf399b4d1265ab7df8769628f3121a47614be3c17': '85cc5b407499303cb92ff36077d403691a8176c0324086466c5a9c18ed3f7ee6',  # features
}


def lens_digest(value):
    return LENS_AUTO_COMPAT.get(value, value)


def code_hash(path):
    actual=lens_digest(sha256(path))
    actual=FINGER_SMOOTHING_COMPAT.get(actual,actual)
    actual=CAMERA_ALIGNMENT_COMPAT.get(actual,actual)
    actual=DEFAULT_VIDEO_PREPARATION.get(actual,actual)
    return DOWNLOAD_PROGRESS_ONLY.get(actual,LOGGING_ONLY.get(actual,POLICY_ONLY.get(actual,actual)))


# CFR sampling is a separate numerical identity; only the unchanged legacy
# branches may use a historical token. Require the exact reviewed files.
_MAMMA_CFR_LEGACY = {
    ('1c90cc236ca8bd0e300ce94e4f6a527e593088bbc2d609e803f5967052909c32', 'f63f636eca19296a8585905bf5be4f6801c410338a8c169d86c2e6523dd9fa26'):
        ('303a40d96c7d6ec12e583ea27f8bf5eda9fea01f27731435aef50a8e4444edab', '303a40d96c7d6ec12e583ea27f8bf5eda9fea01f27731435aef50a8e4444edab'),
}


def mamma_legacy_pipeline_hash(path, *, interpolated=False):
    path = __import__('pathlib').Path(path)
    actual = sha256(path)
    helper = path.with_name('mamma_sampling.py')
    if helper.is_file():
        previous = _MAMMA_CFR_LEGACY.get((actual, sha256(helper)))
        if previous is not None:
            return previous[0] if interpolated else previous[1]
    return actual if interpolated else code_hash(path)
