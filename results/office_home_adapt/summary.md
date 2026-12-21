# Office-Home M5 budgeted adaptation

## Overall by budget

 method  budget  target_acc_mean  target_acc_std  recovery_mean  source_drop_mean
coreset    0.01           0.8204          0.0668         0.0501           -0.0006
coreset    0.05           0.8368          0.0640         0.2287           -0.0010
coreset    0.10           0.8533          0.0584         0.3957           -0.0024
coreset    0.25           0.8890          0.0467         0.7740           -0.0017
entropy    0.01           0.8236          0.0660         0.0836           -0.0006
entropy    0.05           0.8501          0.0620         0.3835           -0.0013
entropy    0.10           0.8702          0.0550         0.6056           -0.0013
entropy    0.25           0.9020          0.0431         0.9233           -0.0019
 random    0.01           0.8224          0.0658         0.0688           -0.0013
 random    0.05           0.8381          0.0577         0.2313           -0.0019
 random    0.10           0.8558          0.0515         0.4196           -0.0022
 random    0.25           0.8798          0.0454         0.6722           -0.0022

## By target

 target  method  budget  target_acc_mean  target_acc_std  recovery_mean  source_drop_mean
    art coreset    0.01           0.8224          0.0066         0.0140           -0.0004
    art coreset    0.05           0.8314          0.0034         0.1503           -0.0015
    art coreset    0.10           0.8391          0.0041         0.2662           -0.0034
    art coreset    0.25           0.8660          0.0013         0.6723            0.0008
    art entropy    0.01           0.8234          0.0056         0.0292           -0.0011
    art entropy    0.05           0.8438          0.0017         0.3364           -0.0011
    art entropy    0.10           0.8633          0.0058         0.6327           -0.0027
    art entropy    0.25           0.8808          0.0037         0.8955           -0.0050
    art  random    0.01           0.8234          0.0050         0.0271           -0.0019
    art  random    0.05           0.8361          0.0087         0.2207           -0.0023
    art  random    0.10           0.8501          0.0099         0.4315           -0.0042
    art  random    0.25           0.8638          0.0058         0.6371           -0.0046
clipart coreset    0.01           0.7426          0.0064         0.0958           -0.0004
clipart coreset    0.05           0.7665          0.0195         0.2573           -0.0004
clipart coreset    0.10           0.7942          0.0025         0.4335           -0.0015
clipart coreset    0.25           0.8507          0.0067         0.8056           -0.0008
clipart entropy    0.01           0.7477          0.0112         0.1314           -0.0004
clipart entropy    0.05           0.7820          0.0041         0.3539           -0.0034
clipart entropy    0.10           0.8105          0.0031         0.5407           -0.0015
clipart entropy    0.25           0.8664          0.0037         0.9079           -0.0019
clipart  random    0.01           0.7459          0.0003         0.1161           -0.0011
clipart  random    0.05           0.7728          0.0052         0.2940           -0.0027
clipart  random    0.10           0.8007          0.0158         0.4804           -0.0031
clipart  random    0.25           0.8375          0.0043         0.7187           -0.0004
product coreset    0.01           0.8962          0.0045         0.0406           -0.0011
product coreset    0.05           0.9123          0.0032         0.2785           -0.0011
product coreset    0.10           0.9266          0.0032         0.4873           -0.0023
product coreset    0.25           0.9505          0.0024         0.8440           -0.0050
product entropy    0.01           0.8995          0.0028         0.0901           -0.0004
product entropy    0.05           0.9246          0.0034         0.4601            0.0008
product entropy    0.10           0.9368          0.0029         0.6435            0.0004
product entropy    0.25           0.9587          0.0010         0.9666            0.0011
product  random    0.01           0.8977          0.0047         0.0632           -0.0008
product  random    0.05           0.9054          0.0054         0.1793           -0.0008
product  random    0.10           0.9167          0.0099         0.3470            0.0008
product  random    0.25           0.9381          0.0061         0.6609           -0.0015
